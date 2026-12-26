package local.infer.worker

import java.util.concurrent.CountDownLatch
import kotlin.concurrent.thread

// Standalone JVM test. No Android device or large allocation required.
fun main() {
    var reading = MemoryReading(8192*MIB, 4096*MIB, 256*MIB, false)
    fun ledger(mib: Int, auto: Boolean = false) = MemoryLedger(mib, auto) { reading }
    for (limit in listOf(32, 512, 513, 1024)) {
        val budget = ledger(limit)
        check(budget.view().free == limit * MIB)
        val id = budget.reserve(Allocation(weights = limit * MIB))
        check(id > 0 && budget.reserve(Allocation(rx = 1)) == 0L)
        budget.release(id)
        check(budget.drained())
    }
    check(runCatching { ledger(0) }.isFailure)
    check(runCatching { Allocation(weights = Long.MAX_VALUE, kv = 1) }.isFailure)
    check(runCatching { Allocation(tx = -1) }.isFailure)
    check(ledger(4096, true).view().free == 2048*MIB)
    val budget = ledger(1024)
    val gate = CountDownLatch(1)
    val ids = LongArray(2)
    val jobs = listOf(Allocation(weights=480*MIB, kv=128*MIB), Allocation(tx=256*MIB, rx=256*MIB))
    val workers = jobs.mapIndexed { i, allocation ->
        thread { gate.await(); ids[i] = budget.reserve(allocation) }
    }
    gate.countDown()
    workers.forEach { it.join() }
    check(ids.count { it > 0 } == 1)
    val first = ids.max()
    budget.release(first)
    val live = budget.reserve(Allocation(weights=512*MIB))
    budget.release(first)
    reading = reading.copy(available=1024*MIB)
    check(budget.view().free == 256*MIB)
    reading = reading.copy(low=true)
    check(budget.reserve(Allocation(tx=1)) == 0L && budget.view().used == 512*MIB)
    budget.close()
    budget.release(live)
    check(budget.drained() && budget.view().free == 0L)
    reading = MemoryReading(0,0,0,false)
    check(ledger(1024).view().free == 32*MIB)
}
