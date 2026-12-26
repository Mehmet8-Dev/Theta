package local.infer.worker

import android.app.*
import android.content.*
import android.os.*
import org.json.JSONObject
import java.util.UUID

/** One foreground session per process. All state transitions run on the main looper. */
class WorkerService : Service() {
    companion object {
        private const val CHANNEL = "worker-session"
        private const val STOP = "local.infer.worker.STOP"
        private const val ID = 17
        private var state = "paused"
        private var charging = true
        private var limit = 128
        private var backend = "auto"
        private var selected: String? = null
        var observer: ((String) -> Unit)? = null
        var active = false
            private set

        private var ledger: MemoryLedger? = null
        private var automatic = true

        fun memory(ctx: Context, mib: Int, auto: Boolean): Map<String, Any> {
            val current = ledger
            if (active && current != null) return current.view().fields()
            return MemoryLedger(mib, auto) { memoryReading(ctx) }.view().fields()
        }

        fun status(ctx: Context, node: String?): Map<String, Any?> {
            if (!active) {
                val prefs = ctx.getSharedPreferences("memory", MODE_PRIVATE)
                limit = prefs.getInt("mib", limit).coerceAtLeast(32)
                automatic = prefs.getBoolean("automatic", automatic)
            }
            return mapOf("node" to node, "running" to active, "automatic" to automatic,
                "backend" to backend, "selected" to selected, "state" to state, "mib" to limit,
                "charging" to charging, "memory" to memory(ctx, limit, automatic))
        }

        fun launch(ctx: Context, chargingOnly: Boolean, mib: Int, preference: String, auto: Boolean) {
            require(preference in setOf("cpu", "vulkan", "auto"))
            check(!active && ledger?.drained() != false)
            val app = ctx.applicationContext
            val next = MemoryLedger(mib, auto) { memoryReading(app) }
            val snapshot = next.view()
            check((snapshot.memory.total == 0L || mib <= snapshot.memory.maxMiB) && snapshot.free >= 32 * MIB)
            val intent = Intent(ctx, WorkerService::class.java)
            val component = if (Build.VERSION.SDK_INT >= 26) ctx.startForegroundService(intent)
                else ctx.startService(intent)
            checkNotNull(component)
            ledger = next
            automatic = auto
            ctx.getSharedPreferences("memory", MODE_PRIVATE).edit()
                .putInt("mib", mib).putBoolean("automatic", auto).apply()
            charging = chargingOnly
            limit = mib
            backend = preference
            selected = null
            active = true
            state = "connecting"
        }
    }

    private var worker: NativeWorker? = null
    private var stage: ModelStage? = null
    private val main = Handler(Looper.getMainLooper())
    private val manager by lazy { getSystemService(NotificationManager::class.java) }
    private val wake by lazy {
        getSystemService(PowerManager::class.java)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "Theta:computation")
            .apply { setReferenceCounted(false) }
    }
    private val power = object : BroadcastReceiver() {
        override fun onReceive(ctx: Context, intent: Intent) {
            if (charging && worker != null && worker?.charging() != 1) end("power")
        }
    }

    override fun onBind(intent: Intent?) = null

    override fun onCreate() {
        super.onCreate()
        if (Build.VERSION.SDK_INT >= 26) {
            manager.createNotificationChannel(NotificationChannel(CHANNEL, "Worker oturumu",
                NotificationManager.IMPORTANCE_LOW))
        }
        registerReceiver(power, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
    }

    @Suppress("DEPRECATION")
    private fun notification(): Notification {
        val flags = PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        val open = PendingIntent.getActivity(this, 0,
            Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP), flags)
        val stop = PendingIntent.getService(this, 1,
            Intent(this, WorkerService::class.java).setAction(STOP), flags)
        val description = when (state) {
            "connecting" -> "Sunucuya bağlanıyor"
            "offline" -> "Bağlantı bekleniyor"
            "prepared", "running" -> "İşlem sürüyor"
            else -> "Bağlı"
        }
        val builder = if (Build.VERSION.SDK_INT >= 26) Notification.Builder(this, CHANNEL)
            else Notification.Builder(this)
        return builder.setContentTitle("Theta Worker")
            .setSmallIcon(R.drawable.theta_status).setContentIntent(open)
            .setContentText("$description · $limit MiB").setOngoing(true).setOnlyAlertOnce(true)
            .addAction(Notification.Action.Builder(null, "Durdur", stop).build()).build()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == STOP || !active) {
            end("paused")
            return START_NOT_STICKY
        }
        if (worker != null) return START_NOT_STICKY
        try {
            startForeground(ID, notification())
            val prefs = getSharedPreferences("identity", MODE_PRIVATE)
            val budget = checkNotNull(ledger)
            lateinit var current: NativeWorker
            current = NativeWorker(applicationContext, requireNotNull(prefs.getString("alias", null)), budget) { next ->
                main.post {
                    if (worker === current) {
                        if (next == "error") end(next) else update(next)
                    }
                }
            }
            worker = current
            if (charging && current.charging() != 1) {
                end("power")
            } else {
                val config = JSONObject(prefs.all).put("mib", limit).put("backend", backend)
                    .put("boot", UUID.randomUUID().toString().replace("-", ""))
                check(current.start(config.toString()))
                stage = ModelStage(applicationContext, budget, backend).also { it.start() }
                main.post(monitor)
            }
        } catch (_: Exception) {
            end("error")
        }
        return START_NOT_STICKY
    }

    private var lowSamples = 0
    private val monitor = object : Runnable {
        override fun run() {
            if (!active || worker == null) return
            val view = ledger?.view() ?: return
            lowSamples = if (view.memory.low) lowSamples + 1 else 0
            stage?.refresh(view)
            observer?.invoke("memory-update")
            if (lowSamples >= 3) {
                end("memory")
                return
            }
            main.postDelayed(this, 5000)
        }
    }

    @Suppress("DEPRECATION")
    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        // UI_HIDDEN is a lifecycle transition, not a low-memory notification.
        if (level in ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW..ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL ||
            level >= ComponentCallbacks2.TRIM_MEMORY_MODERATE) {
            ledger?.pressure()
            ledger?.view()?.let { stage?.refresh(it) }
        }
    }

    private fun update(next: String) {
        if (next.startsWith("backend=")) {
            selected = next.substringAfter('=')
            observer?.invoke(next)
            return
        }
        // Never keep the CPU awake just to wait for work.
        if (next == "prepared" || next == "running") {
            if (wake.isHeld) wake.release()
            wake.acquire(30 * 60 * 1000L)
        } else if (wake.isHeld) wake.release()
        state = next
        manager.notify(ID, notification())
        observer?.invoke(next)
    }

    private fun end(reason: String) {
        release(reason)
        stopSelf()
    }

    private fun release(reason: String) {
        main.removeCallbacks(monitor)
        ledger?.close()
        stage?.stop()
        stage = null
        worker?.stop()
        worker = null
        if (wake.isHeld) wake.release()
        if (active) {
            active = false
            state = reason
            observer?.invoke(state)
        }
        stopForeground(STOP_FOREGROUND_REMOVE)
    }

    override fun onDestroy() {
        unregisterReceiver(power)
        release("paused")
        super.onDestroy()
    }
}
