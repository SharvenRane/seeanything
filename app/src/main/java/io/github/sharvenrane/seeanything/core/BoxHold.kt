package io.github.sharvenrane.seeanything.core

/**
 * Keeps a box on screen for a few frames after the detector loses it, so a live view does not blink.
 * On still desk and kitchen clips 8 to 11% of boxes were gone by the next sampled frame although the
 * object had not moved. A box is held only while no current box of the same word overlaps it, and
 * for at most [maxAge] frames; changing the words clears everything.
 */
class BoxHold(private val maxAge: Int = 2, private val iouThr: Float = 0.3f) {
    private var held: List<Pair<Detection, Int>> = emptyList()
    private var version = -1

    fun update(current: List<Detection>, wordsVersion: Int): List<Detection> {
        if (wordsVersion != version) {
            version = wordsVersion
            held = emptyList()
        }
        if (maxAge <= 0) return current
        val out = ArrayList(current)
        val next = ArrayList<Pair<Detection, Int>>()
        for (d in current) next.add(d to 0)
        for ((d, age) in held) {
            if (age >= maxAge) continue
            val seen = current.any { it.cls == d.cls && OwlPost.iou(it, d) >= iouThr }
            if (!seen) {
                out.add(d)
                next.add(d to age + 1)
            }
        }
        held = next
        return out
    }

    fun clear() {
        held = emptyList()
    }
}
