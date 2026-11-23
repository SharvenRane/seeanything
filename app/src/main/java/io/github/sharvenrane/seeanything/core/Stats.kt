package io.github.sharvenrane.seeanything.core

/** Least recently used cache of word -> text embedding, so switching back to a word is free. */
class TextCache(private val capacity: Int = 64) {
    private val map = object : LinkedHashMap<String, FloatArray>(16, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, FloatArray>?) = size > capacity
    }

    @Synchronized fun get(word: String): FloatArray? = map[key(word)]
    @Synchronized fun put(word: String, e: FloatArray) { map[key(word)] = e }
    @Synchronized fun size(): Int = map.size
    @Synchronized fun clear() = map.clear()

    companion object {
        fun key(word: String) = word.trim().lowercase()

        /** "Cup, red mug,,keys " -> ["cup", "red mug", "keys"]: comma separated, trimmed, unique, non empty. */
        fun parseWords(text: String): List<String> =
            text.split(',').map { it.trim().lowercase() }.filter { it.isNotEmpty() }.distinct()
    }
}

/** Latency samples per stage in milliseconds with percentile summaries. */
class LatencyStats {
    private val samples = HashMap<String, ArrayList<Double>>()

    @Synchronized fun add(stage: String, ms: Double) {
        samples.getOrPut(stage) { ArrayList() }.add(ms)
    }

    @Synchronized fun stages(): Set<String> = samples.keys.toSet()

    @Synchronized fun summary(stage: String): Summary? {
        val s = samples[stage] ?: return null
        if (s.isEmpty()) return null
        val sorted = s.sorted()
        return Summary(sorted.size, sorted.average(), pct(sorted, 50.0), pct(sorted, 90.0), pct(sorted, 99.0), sorted.first(), sorted.last())
    }

    @Synchronized fun last(stage: String): Double? = samples[stage]?.lastOrNull()

    @Synchronized fun clear() = samples.clear()

    data class Summary(val n: Int, val mean: Double, val p50: Double, val p90: Double, val p99: Double, val min: Double, val max: Double)

    companion object {
        /** Linear interpolation percentile (numpy's default), sorted input. */
        fun pct(sorted: List<Double>, p: Double): Double {
            if (sorted.isEmpty()) return Double.NaN
            if (sorted.size == 1) return sorted[0]
            val pos = p / 100.0 * (sorted.size - 1)
            val lo = pos.toInt()
            val hi = minOf(lo + 1, sorted.size - 1)
            return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo)
        }
    }
}

/** Frames per second over a sliding window of completion timestamps. */
class FpsMeter(private val windowMs: Long = 1000) {
    private val times = ArrayDeque<Long>()

    @Synchronized fun tick(nowMs: Long): Double {
        times.addLast(nowMs)
        while (times.isNotEmpty() && nowMs - times.first() > windowMs) times.removeFirst()
        return fps()
    }

    @Synchronized fun fps(): Double {
        if (times.size < 2) return 0.0
        val span = times.last() - times.first()
        return if (span <= 0) 0.0 else (times.size - 1) * 1000.0 / span
    }
}
