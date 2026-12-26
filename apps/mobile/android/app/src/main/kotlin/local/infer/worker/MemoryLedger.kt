package local.infer.worker

internal const val MIB = 1048576L

internal data class MemoryReading(
    val total: Long, val available: Long, val threshold: Long, val low: Boolean
) {
    val margin = maxOf(128 * MIB, total / 16)
    val safe = when {
        low -> 0L
        total <= 0 -> 32 * MIB
        else -> (available.coerceIn(0, total) - threshold.coerceIn(0, total) - margin).coerceAtLeast(0)
    }
    val maxMiB = (total / MIB).coerceIn(32, Int.MAX_VALUE.toLong()).toInt()
}

internal data class Allocation(
    val weights: Long = 0, val kv: Long = 0, val workspace: Long = 0,
    val tx: Long = 0, val rx: Long = 0, val tensors: Long = 0
) {
    val bytes = listOf(weights, kv, workspace, tx, rx, tensors).fold(0L) { sum, value ->
        require(value >= 0 && value <= Long.MAX_VALUE - sum)
        sum + value
    }
}

/** One owner per foreground session. Old handles cannot release a new reservation. */
internal class MemoryLedger(val mib: Int, val automatic: Boolean, private val read: () -> MemoryReading) {
    init { require(mib >= 32) }
    private val ceiling = mib * MIB
    private val entries = mutableMapOf<Long, Allocation>()
    private var next = 0L
    private var closed = false
    private var pressureUntil: Long? = null

    data class View(
        val memory: MemoryReading, val used: Long, val model: Long, val transfer: Long,
        val recommended: Long, val free: Long, val reason: String
    )

    @Synchronized fun view(): View {
        val m = read()
        val used = entries.values.sumOf { it.bytes }
        val model = entries.values.filter { it.weights > 0 }.sumOf { it.bytes }
        val blocked = closed || m.low || pressureUntil?.let { it - System.nanoTime() > 0 } == true
        // Android's available value already reflects resident pages. Only the
        // user ceiling and the automatic cap need to subtract our commitments.
        val recommended = minOf(m.total.coerceAtLeast(128 * MIB) / 4, used + m.safe)
        val cap = if (automatic || m.total <= 0) minOf(ceiling, recommended) else ceiling
        val free = if (blocked) 0L else minOf((cap - used).coerceAtLeast(0), m.safe)
        val reason = when {
            blocked -> "pressure"
            m.total <= 0 -> "unknown"
            free == m.safe -> "system"
            cap < ceiling -> "auto"
            else -> "user"
        }
        return View(m, used, model, used-model, recommended, free, reason)
    }

    @Synchronized fun reserve(part: Allocation): Long {
        if (part.bytes <= 0 || part.bytes > view().free) return 0
        val id = ++next
        entries[id] = part
        return id
    }
    @Synchronized fun release(id: Long) { entries.remove(id) }
    @Synchronized fun pressure() { pressureUntil = System.nanoTime() + 15_000_000_000L }
    @Synchronized fun close() { closed = true }
    @Synchronized fun drained() = entries.isEmpty()
}
