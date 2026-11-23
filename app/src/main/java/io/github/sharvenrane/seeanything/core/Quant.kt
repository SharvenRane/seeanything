package io.github.sharvenrane.seeanything.core

import kotlin.math.round

/**
 * Affine quantization for static INT8 exports with integer I/O (w8a16 = int16, w8a8 = int8):
 * q = clamp(round_half_even(x / scale) + zero_point), x = (q - zero_point) * scale.
 * Same rule as toolkit runtimes.quantize / dequantize and TFLite's own reference kernels.
 */
class QuantSpec(val dtype: String, val scale: Float, val zeroPoint: Int, val shape: IntArray? = null) {
    val isQuantized get() = scale > 0f && (dtype == "int16" || dtype == "int8")
}

object Quant {
    /**
     * Camera byte (0..255) -> int8 for an input that takes the byte as x = b / 255 quantized with (scale, zp).
     * Same rounding as toInt8 on b / 255f, so packing through the table is bit identical to the float path.
     * For the byte pixel graphs (scale 1/255, zero point -128) this is simply b - 128.
     */
    fun int8Lut(scale: Float, zp: Int): ByteArray = toInt8(FloatArray(256) { it / 255f }, scale, zp)

    fun toInt16(x: FloatArray, scale: Float, zp: Int, out: ShortArray = ShortArray(x.size)): ShortArray {
        for (i in x.indices) {
            val q = round((x[i] / scale).toDouble()) + zp
            out[i] = q.coerceIn(Short.MIN_VALUE.toDouble(), Short.MAX_VALUE.toDouble()).toInt().toShort()
        }
        return out
    }

    fun toInt8(x: FloatArray, scale: Float, zp: Int, out: ByteArray = ByteArray(x.size)): ByteArray {
        for (i in x.indices) {
            val q = round((x[i] / scale).toDouble()) + zp
            out[i] = q.coerceIn(-128.0, 127.0).toInt().toByte()
        }
        return out
    }

    fun fromInt16(q: ShortArray, scale: Float, zp: Int): FloatArray = FloatArray(q.size) { (q[it] - zp) * scale }

    fun fromInt8(q: ByteArray, scale: Float, zp: Int): FloatArray = FloatArray(q.size) { (q[it] - zp) * scale }
}
