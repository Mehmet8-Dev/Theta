package local.infer.worker

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.os.FileObserver
import android.os.Handler
import android.os.Looper
import org.json.JSONObject
import java.io.File

/**
 * A paired, user-started foreground session owns at most one model process.
 * Debug provisioning uses an atomic rename in private storage via ADB run-as.
 * There is no exported intent, shell command or executable path in the ticket.
 */
@Suppress("DEPRECATION")
internal class ModelStage(private val ctx: Context, private val ledger: MemoryLedger, private val preference: String) {
    private val root = File(ctx.cacheDir, "stages").apply { mkdirs() }
    private val thermal = File(root, "thermal.json")
    private var sampling = false
    private val pressure = File(root, "memory.pressure")
    private val binary = File(ctx.applicationInfo.nativeLibraryDir, "libtheta_stage.so")
    private val main = Handler(Looper.getMainLooper())
    private var child: Process? = null
    private var closed = false
    private val watcher = object : FileObserver(root.absolutePath, FileObserver.MOVED_TO) {
        override fun onEvent(event: Int, path: String?) {
            if (path != null && path.matches(Regex("[a-f0-9]{24}\\.ready"))) {
                main.post { accept(path.substringBefore('.')) }
            }
        }
    }

    fun start() {
        if (!binary.canExecute()) return
        watcher.startWatching()
        refresh(ledger.view())
    }

    // Use the existing service monitor cadence. The native process ignores
    // duplicate timestamps and never needs privileged shell access.
    private fun sampleThermal() {
        if (!sampling || closed) return
        runCatching {
            val sample = JSONObject().put("timestamp_ms", System.currentTimeMillis())
            if (Build.VERSION.SDK_INT >= 29) {
                runCatching { ctx.getSystemService(PowerManager::class.java).currentThermalStatus }
                    .onSuccess { sample.put("status", it) }
            }
            val battery = ctx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            battery?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
                ?.takeIf { it in -400..1000 }?.let { sample.put("battery_mc", it * 100) }
            when (battery?.getIntExtra(BatteryManager.EXTRA_STATUS, -1)) {
                BatteryManager.BATTERY_STATUS_CHARGING, BatteryManager.BATTERY_STATUS_FULL ->
                    sample.put("charging", true)
                BatteryManager.BATTERY_STATUS_DISCHARGING, BatteryManager.BATTERY_STATUS_NOT_CHARGING ->
                    sample.put("charging", false)
            }
            val temp = File(root, "thermal.tmp")
            temp.writeText(sample.toString())
            temp.renameTo(thermal)
        }
    }

    private var published = -1L
    fun refresh(view: MemoryLedger.View) {
        if (closed || !binary.canExecute()) return
        runCatching {
            if (view.reason == "pressure" || view.memory.safe == 0L) {
                pressure.createNewFile()
            } else if (pressure.exists()) {
                pressure.delete()
            }
        }
        if (child == null) {
            sampling = false
            thermal.delete()
        } else {
            sampleThermal()
        }
        val free = if (child == null) view.free / MIB else 0L
        if (published == free) return
        val temp = File(root, "active.tmp")
        runCatching {
            temp.writeText("v2:$free")
            if (temp.renameTo(File(root, "active"))) published = free
        }
    }

    private fun accept(name: String) {
        if (closed) return
        val ticket = File(root, "$name.ready")
        val dir = File(root, name)
        var lease = 0L
        var result = "invalid"
        try {
            require(child == null && dir.canonicalFile.parentFile == root.canonicalFile)
            require(ticket.length() in 1L..2048L)
            val job = JSONObject(ticket.readText())
            val rank = job.getInt("rank")
            val hash = job.getString("digest")
            val backend = job.getString("backend")
            val bytes = job.getLong("budget")
            require(rank in 1..3 && hash.matches(Regex("[a-f0-9]{64}")))
            require(backend in setOf("cpu", "vulkan:0"))
            require(preference == "auto" || preference == backend.substringBefore(':'))
            require(job.getInt("version") == 2)
            val parts = job.getJSONObject("allocation")
            val allocation = Allocation(weights = parts.getLong("weights"), kv = parts.getLong("kv"),
                workspace = parts.getLong("workspace"), tx = parts.getLong("tx"), rx = parts.getLong("rx"))
            require(allocation.weights > 0 && allocation.kv > 0 && allocation.workspace > 0 &&
                allocation.tx > 0 && allocation.rx > 0 && bytes == allocation.weights + allocation.kv)
            result = "budget"
            lease = ledger.reserve(allocation)
            check(lease > 0)
            result = "launch"
            sampling = job.optBoolean("thermal", false)
            sampleThermal()
            val process = ProcessBuilder(binary.absolutePath, "serve", dir.absolutePath,
                rank.toString(), hash, backend, bytes.toString())
                .redirectErrorStream(true)
                .apply {
                    environment()["THETA_PRESSURE_FILE"] = pressure.absolutePath
                    environment()["THETA_THERMAL_FILE"] = thermal.absolutePath
                }.start()
            child = process
            val handle = lease
            Thread {
                try {
                    process.inputStream.use { stream ->
                        val scratch = ByteArray(4096)
                        while (stream.read(scratch) >= 0) { /* no prompt logging */ }
                    }
                    process.waitFor()
                } finally {
                    process.destroy()
                    process.waitFor()
                    ledger.release(handle)
                    dir.deleteRecursively()
                    main.post { if (child === process) { child = null; refresh(ledger.view()) } }
                }
            }.start()
            lease = 0L
            result = "accepted"
            refresh(ledger.view())
        } catch (_: Exception) {
            // The controller can report refusal without waiting for QUIC timeout.
            if (lease != 0L) {
                child?.destroy()
                child?.waitFor()
                child = null
                ledger.release(lease)
            }
            if (child == null) dir.deleteRecursively()
        } finally {
            ticket.delete()
            runCatching {
                val temp = File(root, "$name.tmp")
                temp.writeText(result)
                temp.renameTo(File(root, "$name.reply"))
            }
        }
    }

    fun stop() {
        closed = true
        thermal.delete()
        watcher.stopWatching()
        File(root, "active").delete()
        child?.destroy()
        child = null
    }
}
