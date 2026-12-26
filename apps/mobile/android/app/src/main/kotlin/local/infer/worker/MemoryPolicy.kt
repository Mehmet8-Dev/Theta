package local.infer.worker

import android.app.ActivityManager
import android.content.Context

internal fun memoryReading(ctx: Context): MemoryReading = runCatching {
    val m = ActivityManager.MemoryInfo()
    ctx.getSystemService(ActivityManager::class.java).getMemoryInfo(m)
    MemoryReading(m.totalMem, m.availMem, m.threshold, m.lowMemory)
}.getOrElse { MemoryReading(0, 0, 0, false) }

internal fun MemoryLedger.View.fields() = mapOf(
    "total" to memory.total, "available" to memory.available,
    "margin" to memory.margin, "threshold" to memory.threshold,
    "recommended" to recommended, "effective" to used + free,
    "model" to model, "transfer" to transfer, "reason" to reason,
    "maximum" to memory.maxMiB
)
