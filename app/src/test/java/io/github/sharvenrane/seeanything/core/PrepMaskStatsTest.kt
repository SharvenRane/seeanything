package io.github.sharvenrane.seeanything.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ImagePrepTest {
    @Test
    fun argbUnpacksToRgbFloatsInOrder() {
        val px = intArrayOf(0xFF0080FF.toInt(), 0xFFFFFFFF.toInt())
        val out = ImagePrep.argbToNhwc(px, 2, 1)
        assertEquals(0f, out[0], 0f)
        assertEquals(128f / 255f, out[1], 1e-6f)
        assertEquals(1f, out[2], 0f)
        assertEquals(1f, out[3], 0f)
    }

    @Test
    fun samPlanMatchesToolkitRounding() {
        // python: s = 1024 / max(h, w); int(x * s + 0.5)
        assertEquals(ImagePrep.SamPlan(1.6f, 1024, 768), ImagePrep.samPlan(640, 480))
        val p = ImagePrep.samPlan(427, 640)
        assertEquals(683, p.newW) // 427 * 1.6 = 683.2
        assertEquals(1024, p.newH)
    }

    @Test
    fun samPaddingIsTheSamMean() {
        val px = IntArray(2 * 2) { 0xFF000000.toInt() }
        val out = ImagePrep.samInput(px, 2, 2)
        assertEquals(0f, out[0], 0f) // inside: black
        val o = (0 * 1024 + 2) * 3 // first padded pixel on row 0
        assertEquals(123.675f / 255f, out[o], 1e-6f)
        assertEquals(116.28f / 255f, out[o + 1], 1e-6f)
        assertEquals(103.53f / 255f, out[o + 2], 1e-6f)
        val last = out.size - 3
        assertEquals(123.675f / 255f, out[last], 1e-6f)
    }

    @Test
    fun boxToSamScales() {
        val b = ImagePrep.boxToSam(Detection(10f, 20f, 30f, 40f, 1f, 0), 1.6f)
        assertEquals(16f, b[0], 1e-5f); assertEquals(64f, b[3], 1e-5f)
    }
}

class ImagePrepInt8Test {
    private val lut = Quant.int8Lut(1f / 255f, -128)

    @Test
    fun argbPacksToRgbBytesInOrder() {
        val out = ByteArray(6)
        ImagePrep.argbToInt8(intArrayOf(0xFF0080FF.toInt(), 0xFFFFFFFF.toInt()), 2, lut, out)
        assertEquals(listOf<Byte>(-128, 0, 127, 127, 127, 127), out.toList())
    }

    @Test
    fun samBytePaddingIsTheRoundedMean() {
        val out = ByteArray(1024 * 1024 * 3)
        ImagePrep.samInputInt8(IntArray(4) { 0xFF000000.toInt() }, 2, 2, lut, out)
        assertEquals(-128, out[0].toInt())
        val o = 2 * 3
        assertEquals(124 - 128, out[o].toInt()); assertEquals(116 - 128, out[o + 1].toInt()); assertEquals(104 - 128, out[o + 2].toInt())
    }
}

class MaskPostTest {
    private fun square(x0: Int, y0: Int, x1: Int, y1: Int): FloatArray {
        val l = FloatArray(MaskPost.LOW * MaskPost.LOW) { -5f }
        for (y in y0 until y1) for (x in x0 until x1) l[y * MaskPost.LOW + x] = 5f
        return l
    }

    @Test
    fun validRegionCoversOnlyRealPixels() {
        // 640 x 480 frame -> 1024 x 768 -> 256 x 192 cells
        assertEquals(MaskPost.Region(256, 192), MaskPost.validRegion(640, 480, 1.6f))
    }

    @Test
    fun outlineOfASquareIsItsBorder() {
        val pts = MaskPost.outline(square(10, 10, 20, 20), 640, 480, 1.6f)
        // a 10 x 10 cell square has 36 border cells
        assertEquals(36 * 2, pts.size)
        val k = 4f / 1.6f // frame pixels per cell
        assertEquals((10 + 0.5f) * k, pts[0], 1e-4f)
        assertEquals((10 + 0.5f) * k, pts[1], 1e-4f)
    }

    @Test
    fun maskInPaddingIsIgnoredAndRegionEdgeCountsAsBorder() {
        // rows 192.. are padding for a 640 x 480 frame
        val pts = MaskPost.outline(square(0, 190, 4, 256), 640, 480, 1.6f)
        // only rows 190 and 191 are valid: 2 x 4 cells, all on the border
        assertEquals(8 * 2, pts.size)
        assertEquals(8f / (256 * 192), MaskPost.coverage(square(0, 190, 4, 256), 640, 480, 1.6f), 1e-7f)
    }

    @Test
    fun squashedOutlineScalesEachAxisToTheFrame() {
        // EdgeTAM: 640 x 480 frame squashed to 1024, so a cell is 2.5 px wide and 1.875 px tall; no padding region
        val pts = MaskPost.outlineSquashed(square(0, 250, 2, 256), 640, 480)
        val xs = pts.filterIndexed { i, _ -> i % 2 == 0 }.toSet()
        val ys = pts.filterIndexed { i, _ -> i % 2 == 1 }.toSet()
        assertEquals(setOf(1.25f, 3.75f), xs)
        assertEquals(250.5f * 1.875f, ys.min(), 1e-4f)
        assertEquals(255.5f * 1.875f, ys.max(), 1e-4f)
    }

    @Test
    fun outlineReadsOneRowOfABatchedOutput() {
        val one = square(10, 10, 20, 20)
        val batch = FloatArray(3 * one.size) { -5f }
        one.copyInto(batch, 2 * one.size)
        val a = MaskPost.outline(one, 640, 480, 1.6f)
        val b = MaskPost.outline(batch, 640, 480, 1.6f, 2 * one.size)
        assertEquals(a.toList(), b.toList())
        assertEquals(0, MaskPost.outline(batch, 640, 480, 1.6f, 0).size)
    }

    @Test
    fun emptyMaskHasNoOutline() {
        assertEquals(0, MaskPost.outline(FloatArray(256 * 256) { -1f }, 640, 480, 1.6f).size)
    }
}

class StatsTest {
    @Test
    fun percentileMatchesNumpyLinear() {
        val s = listOf(1.0, 2.0, 3.0, 4.0)
        assertEquals(2.5, LatencyStats.pct(s, 50.0), 1e-12)
        assertEquals(3.7, LatencyStats.pct(s, 90.0), 1e-12)
        assertEquals(1.0, LatencyStats.pct(s, 0.0), 1e-12)
        assertEquals(4.0, LatencyStats.pct(s, 100.0), 1e-12)
        assertEquals(7.0, LatencyStats.pct(listOf(7.0), 99.0), 0.0)
        assert(LatencyStats.pct(emptyList(), 50.0).isNaN())
    }

    @Test
    fun latencySummary() {
        val st = LatencyStats()
        listOf(10.0, 20.0, 30.0).forEach { st.add("owl_image", it) }
        val s = st.summary("owl_image")!!
        assertEquals(3, s.n); assertEquals(20.0, s.mean, 1e-12); assertEquals(20.0, s.p50, 1e-12)
        assertNull(st.summary("missing"))
    }

    @Test
    fun parseWordsSplitsTrimsAndDedups() {
        assertEquals(listOf("cup", "red mug", "keys"), TextCache.parseWords(" Cup, red mug,,keys ,CUP"))
        assertEquals(emptyList<String>(), TextCache.parseWords(" , ,"))
    }

    @Test
    fun textCacheEvictsLeastRecentlyUsed() {
        val c = TextCache(2)
        c.put("a", floatArrayOf(1f)); c.put("b", floatArrayOf(2f))
        c.get("a") // a is now most recent
        c.put("c", floatArrayOf(3f))
        assertNull(c.get("b"))
        assertEquals(2, c.size())
        assertEquals(1f, c.get(" A ")!![0], 0f)
    }

    @Test
    fun fpsOverWindow() {
        val f = FpsMeter(1000)
        for (t in 0L..1000L step 100) f.tick(t)
        assertEquals(10.0, f.fps(), 1e-9)
    }

    @Test
    fun miniJsonReadsEscapes() {
        val m = MiniJson.parseStringIntMap("{\"a\": 1, \"\\u0120b\\\"\": 22 ,\"c\\\\\":-3}")
        assertEquals(mapOf("a" to 1, "Ġb\"" to 22, "c\\" to -3), m)
    }
}

class QuantTest {
    @Test
    fun int8LutIsByteMinus128ForBytePixelGraphs() {
        val lut = Quant.int8Lut(1f / 255f, -128)
        for (b in 0..255) assertEquals((b - 128).toByte(), lut[b])
    }

    @Test
    fun int8LutMatchesTheFloatPathForW8a8() {
        val s = 0.0039155f
        val lut = Quant.int8Lut(s, -128)
        val viaFloat = Quant.toInt8(FloatArray(256) { it / 255f }, s, -128)
        assertEquals(viaFloat.toList(), lut.toList())
    }

    @Test
    fun int16RoundTripAndRounding() {
        val s = 1f / 1024f
        val q = Quant.toInt16(floatArrayOf(0f, 1f, -1f, 0.5f / 1024f, 1.5f / 1024f, 100f), s, 0)
        // round half to even: 0.5 -> 0, 1.5 -> 2; 100 saturates at 32767
        assertEquals(listOf<Short>(0, 1024, -1024, 0, 2, 32767), q.toList())
        val back = Quant.fromInt16(q, s, 0)
        assertEquals(1f, back[1], 0f)
        assertEquals(32767f / 1024f, back[5], 1e-6f)
    }

    @Test
    fun int8WithZeroPointSaturates() {
        val q = Quant.toInt8(floatArrayOf(0f, 2.82f, -1000f, 1000f), 2.82f, -128)
        assertEquals(listOf<Byte>(-128, -127, -128, 127), q.toList())
        assertEquals(2.82f, Quant.fromInt8(byteArrayOf(-127), 2.82f, -128)[0], 1e-6f)
    }
}
