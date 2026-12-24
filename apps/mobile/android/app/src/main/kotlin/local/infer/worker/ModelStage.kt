package local.infer.worker

import android.content.Context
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
internal class ModelStage(ctx: Context, private val limitMiB: Int, private val preference: String) {
    private val root = File(ctx.cacheDir, "stages").apply { mkdirs() }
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
        File(root, "active").writeText(limitMiB.toString())
    }

    private fun accept(name: String) {
        if (closed) return
        val ticket = File(root, "$name.ready")
        val dir = File(root, name)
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
            require(bytes in 1L..(limitMiB.toLong() shl 20))
            val process = ProcessBuilder(binary.absolutePath, "serve", dir.absolutePath,
                rank.toString(), hash, backend, bytes.toString())
                .redirectErrorStream(true).start()
            child = process
            Thread {
                try {
                    process.inputStream.use { stream ->
                        val scratch = ByteArray(4096)
                        while (stream.read(scratch) >= 0) { /* no prompt logging */ }
                    }
                    process.waitFor()
                } finally {
                    process.destroy()
                    dir.deleteRecursively()
                    main.post { if (child === process) child = null }
                }
            }.start()
        } catch (_: Exception) {
            // Refusal is visible to the controller as a failed group handshake.
            if (child == null) dir.deleteRecursively()
        } finally {
            ticket.delete()
        }
    }

    fun stop() {
        closed = true
        watcher.stopWatching()
        File(root, "active").delete()
        child?.destroy()
        child = null
    }
}
