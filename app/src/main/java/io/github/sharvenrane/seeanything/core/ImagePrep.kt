package io.github.sharvenrane.seeanything.core

/**
 * Pixel packing for the two image graphs. Both take NHWC float32 in 0..1; normalisation happens
 * inside the exported graphs. Resizing itself is done by the platform (Bitmap scaling) so these
 * functions only pack already scaled ARGB pixels, which keeps them testable on the JVM.
 */
object ImagePrep {
    const val OWL_SIZE = 768
    const val SAM_SIZE = 1024
    // SAM pixel mean / 255: padding with it normalises to exactly 0, as in SAM's own preprocess
    val SAM_PAD = floatArrayOf(123.675f / 255f, 116.28f / 255f, 103.53f / 255f)

    /** ARGB pixels (w x h, row major) -> NHWC RGB floats in 0..1. */
    fun argbToNhwc(px: IntArray, w: Int, h: Int, out: FloatArray = FloatArray(w * h * 3)): FloatArray {
        require(px.size >= w * h && out.size >= w * h * 3)
        var o = 0
        for (k in 0 until w * h) {
            val c = px[k]
            out[o++] = ((c shr 16) and 0xff) / 255f
            out[o++] = ((c shr 8) and 0xff) / 255f
            out[o++] = (c and 0xff) / 255f
        }
        return out
    }

    /** ARGB pixels -> NHWC int8 through a byte lookup table (see Quant.int8Lut); no float math, no allocation. */
    fun argbToInt8(px: IntArray, n: Int, lut: ByteArray, out: ByteArray) {
        require(px.size >= n && out.size >= n * 3 && lut.size == 256)
        var o = 0
        for (k in 0 until n) {
            val c = px[k]
            out[o] = lut[(c shr 16) and 0xff]
            out[o + 1] = lut[(c shr 8) and 0xff]
            out[o + 2] = lut[c and 0xff]
            o += 3
        }
    }

    // the SAM mean as the nearest bytes, for padding byte input graphs (normalises to within 0.01 of 0)
    val SAM_PAD_BYTES = intArrayOf(124, 116, 104)

    /** Byte version of samInput: scaled ARGB (newW x newH) -> 1024 x 1024 NHWC int8 with the mean in the padding. */
    fun samInputInt8(px: IntArray, newW: Int, newH: Int, lut: ByteArray, out: ByteArray) {
        require(px.size >= newW * newH && newW <= SAM_SIZE && newH <= SAM_SIZE && out.size >= SAM_SIZE * SAM_SIZE * 3)
        val p0 = lut[SAM_PAD_BYTES[0]]; val p1 = lut[SAM_PAD_BYTES[1]]; val p2 = lut[SAM_PAD_BYTES[2]]
        var o = 0
        for (y in 0 until SAM_SIZE) {
            val row = y * newW
            for (x in 0 until SAM_SIZE) {
                if (y < newH && x < newW) {
                    val c = px[row + x]
                    out[o] = lut[(c shr 16) and 0xff]; out[o + 1] = lut[(c shr 8) and 0xff]; out[o + 2] = lut[c and 0xff]
                } else {
                    out[o] = p0; out[o + 1] = p1; out[o + 2] = p2
                }
                o += 3
            }
        }
    }

    data class SamPlan(val scale: Float, val newW: Int, val newH: Int)

    /** Longest side to 1024, same rounding as the toolkit (int(x * s + 0.5)). */
    fun samPlan(w: Int, h: Int): SamPlan {
        val s = SAM_SIZE.toFloat() / maxOf(w, h)
        return SamPlan(s, (w * s + 0.5f).toInt(), (h * s + 0.5f).toInt())
    }

    /** Scaled ARGB (newW x newH) -> 1024 x 1024 NHWC with the SAM mean in the bottom and right padding. */
    fun samInput(px: IntArray, newW: Int, newH: Int, out: FloatArray = FloatArray(SAM_SIZE * SAM_SIZE * 3)): FloatArray {
        require(px.size >= newW * newH && newW <= SAM_SIZE && newH <= SAM_SIZE)
        var o = 0
        for (y in 0 until SAM_SIZE) {
            for (x in 0 until SAM_SIZE) {
                if (y < newH && x < newW) {
                    val c = px[y * newW + x]
                    out[o] = ((c shr 16) and 0xff) / 255f
                    out[o + 1] = ((c shr 8) and 0xff) / 255f
                    out[o + 2] = (c and 0xff) / 255f
                } else {
                    out[o] = SAM_PAD[0]; out[o + 1] = SAM_PAD[1]; out[o + 2] = SAM_PAD[2]
                }
                o += 3
            }
        }
        return out
    }

    /** Frame box (x0, y0, x1, y1) -> the decoder's box input in the 1024 frame. */
    fun boxToSam(d: Detection, scale: Float): FloatArray = floatArrayOf(d.x0 * scale, d.y0 * scale, d.x1 * scale, d.y1 * scale)
}
