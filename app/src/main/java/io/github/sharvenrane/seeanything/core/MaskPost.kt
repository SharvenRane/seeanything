package io.github.sharvenrane.seeanything.core

import kotlin.math.ceil
import kotlin.math.min

/**
 * MobileSAM low resolution logits ([256 x 256] covering the padded 1024 frame) -> outline points in
 * frame pixels. A cell is an outline cell when it is inside the mask (logit > 0) and at least one of
 * its 4 neighbours is outside the mask or outside the valid (unpadded) region.
 */
object MaskPost {
    const val LOW = 256
    const val CELL = ImagePrep.SAM_SIZE / LOW // 4 pixels of the 1024 frame per cell

    data class Region(val w: Int, val h: Int)

    /** Cells of the 256 grid that hold real image pixels (the rest is padding). */
    fun validRegion(frameW: Int, frameH: Int, scale: Float): Region {
        val vw = min(LOW, ceil(frameW * scale / CELL).toInt())
        val vh = min(LOW, ceil(frameH * scale / CELL).toInt())
        return Region(vw, vh)
    }

    /** offset: start of this mask in a batched decoder output (row k of [B, 256, 256] starts at k * 256 * 256). */
    fun inside(logits: FloatArray, region: Region, offset: Int = 0): BooleanArray {
        require(logits.size >= offset + LOW * LOW)
        val m = BooleanArray(region.w * region.h)
        for (y in 0 until region.h) for (x in 0 until region.w) m[y * region.w + x] = logits[offset + y * LOW + x] > 0f
        return m
    }

    /** Flat (x, y) pairs in frame pixels at cell centres. */
    fun outline(logits: FloatArray, frameW: Int, frameH: Int, scale: Float, offset: Int = 0): FloatArray {
        val r = validRegion(frameW, frameH, scale)
        val k = CELL / scale
        return border(inside(logits, r, offset), r, k, k)
    }

    /**
     * EdgeTAM (SAM 2) masks: the frame was squashed to 1024 x 1024, so the whole 256 grid is image and a
     * cell is frameW / 256 wide and frameH / 256 tall.
     */
    fun outlineSquashed(logits: FloatArray, frameW: Int, frameH: Int, offset: Int = 0): FloatArray {
        val r = Region(LOW, LOW)
        return border(inside(logits, r, offset), r, frameW / LOW.toFloat(), frameH / LOW.toFloat())
    }

    private fun border(m: BooleanArray, r: Region, kx: Float, ky: Float): FloatArray {
        val pts = ArrayList<Float>()
        fun on(x: Int, y: Int) = x >= 0 && y >= 0 && x < r.w && y < r.h && m[y * r.w + x]
        for (y in 0 until r.h) for (x in 0 until r.w) {
            if (!m[y * r.w + x]) continue
            if (!on(x - 1, y) || !on(x + 1, y) || !on(x, y - 1) || !on(x, y + 1)) {
                pts.add((x + 0.5f) * kx)
                pts.add((y + 0.5f) * ky)
            }
        }
        return pts.toFloatArray()
    }

    /** Share of valid cells inside the mask (cheap sanity number for logs and the bench). */
    fun coverage(logits: FloatArray, frameW: Int, frameH: Int, scale: Float): Float {
        val r = validRegion(frameW, frameH, scale)
        val m = inside(logits, r)
        return if (m.isEmpty()) 0f else m.count { it }.toFloat() / m.size
    }
}
