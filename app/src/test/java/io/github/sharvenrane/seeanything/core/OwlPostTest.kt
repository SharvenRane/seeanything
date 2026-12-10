package io.github.sharvenrane.seeanything.core

import org.junit.Assert.assertEquals
import org.junit.Test
import kotlin.math.abs

class OwlPostTest {
    /** Parses owlpost_golden.txt written by toolkit/src/seeanything_export/golden.py. */
    private class Golden(text: String) {
        val rows: Map<String, List<FloatArray>>
        val dims: IntArray

        init {
            val m = LinkedHashMap<String, MutableList<FloatArray>>()
            var d = IntArray(0)
            for (line in text.split('\n')) {
                if (line.isBlank()) continue
                val parts = line.trim().split(' ')
                when (parts[0]) {
                    "dims" -> d = parts.drop(1).map { it.toInt() }.toIntArray()
                    "ndet" -> m.getOrPut("ndet") { ArrayList() }.add(floatArrayOf(parts[1].toFloat()))
                    else -> m.getOrPut(parts[0]) { ArrayList() }.add(parts.drop(1).map { it.toFloat() }.toFloatArray())
                }
            }
            rows = m
            dims = d
        }

        fun one(k: String) = rows.getValue(k)[0]
    }

    private val g by lazy { Golden(requireNotNull(javaClass.getResourceAsStream("/owlpost_golden.txt")).bufferedReader().readText()) }

    @Test
    fun scoresMatchThePythonHead() {
        val (p, d, q) = Triple(g.dims[0], g.dims[1], g.dims[2])
        val te = (0 until q).map { j -> g.one("te").copyOfRange(j * d, (j + 1) * d) }
        val got = OwlPost.scores(g.one("ce"), g.one("shift"), g.one("scale"), te, d)
        val want = g.one("probs")
        assertEquals(p * q, got.size)
        for (i in got.indices) assertEquals("score $i", want[i], got[i], 1e-5f)
    }

    @Test
    fun decodeMatchesThePythonDecode() {
        val (p, d, q) = Triple(g.dims[0], g.dims[1], g.dims[2])
        val w = g.dims[3]
        val h = g.dims[4]
        val te = (0 until q).map { j -> g.one("te").copyOfRange(j * d, (j + 1) * d) }
        val sc = OwlPost.scores(g.one("ce"), g.one("shift"), g.one("scale"), te, d)
        val dets = OwlPost.decode(sc, q, g.one("boxes"), w, h, conf = 0.10f, nmsIou = 0.5f, maxDet = 50)
        val want = g.rows["det"] ?: emptyList()
        assertEquals(g.one("ndet")[0].toInt(), dets.size)
        assert(dets.size < p) { "the golden case should exercise NMS or the threshold" }
        for ((k, wd) in want.withIndex()) {
            val got = dets[k]
            val v = floatArrayOf(got.x0, got.y0, got.x1, got.y1, got.score, got.cls.toFloat())
            for (j in 0 until 6) assertEquals("det $k field $j", wd[j], v[j], 1e-3f)
        }
    }

    @Test
    fun sigmoidAndNormalize() {
        assertEquals(0.5f, OwlPost.sigmoid(0f), 1e-7f)
        assertEquals(0.7310586f, OwlPost.sigmoid(1f), 1e-6f)
        val v = OwlPost.normalize(floatArrayOf(3f, 4f))
        assertEquals(0.6f, v[0], 1e-5f)
        assertEquals(0.8f, v[1], 1e-5f)
    }

    @Test
    fun nmsIsClassAwareAndKeepsTheBest() {
        val a = Detection(0f, 0f, 10f, 10f, 0.9f, 0)
        val b = Detection(1f, 1f, 11f, 11f, 0.8f, 0) // overlaps a, same class -> suppressed
        val c = Detection(1f, 1f, 11f, 11f, 0.7f, 1) // same box, other class -> kept
        val d = Detection(50f, 50f, 60f, 60f, 0.6f, 0)
        val kept = OwlPost.nms(listOf(b, c, a, d), 0.5f, 10)
        assertEquals(listOf(a, c, d), kept)
    }

    @Test
    fun iouKnownValues() {
        val a = Detection(0f, 0f, 10f, 10f, 1f, 0)
        assertEquals(1f, OwlPost.iou(a, a), 1e-6f)
        assertEquals(50f / 150f, OwlPost.iou(a, Detection(5f, 0f, 15f, 10f, 1f, 0)), 1e-6f)
        assertEquals(0f, OwlPost.iou(a, Detection(20f, 20f, 30f, 30f, 1f, 0)), 0f)
        assertEquals(0f, OwlPost.iou(Detection(0f, 0f, 0f, 0f, 1f, 0), Detection(0f, 0f, 0f, 0f, 1f, 0)), 0f)
    }

    @Test
    fun decodeMapsNormalisedBoxesToFramePixels() {
        // one patch, one word, logit = (1 + 0) * 10 -> score ~1
        val dets = OwlPost.decode(floatArrayOf(0.99f), 1, floatArrayOf(0.5f, 0.25f, 0.2f, 0.1f), 640, 480)
        assertEquals(1, dets.size)
        val x = dets[0]
        assertEquals(256f, x.x0, 1e-3f); assertEquals(384f, x.x1, 1e-3f)
        assertEquals(96f, x.y0, 1e-3f); assertEquals(144f, x.y1, 1e-3f)
    }

    @Test
    fun belowThresholdGivesNothing() {
        val dets = OwlPost.decode(floatArrayOf(0.05f, 0.09f), 2, floatArrayOf(0.5f, 0.5f, 0.1f, 0.1f), 100, 100)
        assertEquals(0, dets.size)
        assert(abs(OwlPost.DEPLOY_THRESHOLD - 0.10f) < 1e-9f)
    }

    @Test
    fun mouseIsPromptedAsComputerMouse() {
        assertEquals("computer mouse", OwlPost.promptWord("mouse"))
        assertEquals("computer mouse", OwlPost.promptWord(" Mouse "))
        assertEquals("cup", OwlPost.promptWord("cup"))
        assertEquals("computer mouse", OwlPost.promptWord("computer mouse"))
    }
}
