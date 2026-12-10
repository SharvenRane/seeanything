package io.github.sharvenrane.seeanything.core

import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class Detection(
    val x0: Float, val y0: Float, val x1: Float, val y1: Float,
    val score: Float, val cls: Int, val second: Float = 0f,
) {
    val area: Float get() = max(0f, x1 - x0) * max(0f, y1 - y0)
}

/**
 * The prompt dependent half of the OWL-ViT head, computed on the phone so words switch at runtime:
 *   logit[p, q] = (classEmbeds[p] . textEmbed[q] + shift[p]) * scale[p],  score = sigmoid(logit)
 * Same math as toolkit/src/seeanything_export/owl_post.py; unit tests pin both.
 */
object OwlPost {
    const val DEPLOY_THRESHOLD = 0.10f // export and drift checks compare every box above this
    // What the app draws by default: live camera frames scored 0.11 to 0.25 for look alike objects
    // (a mouse as "remote control"). On 33 COCO val photos (cups, bottles, books, phones, remotes,
    // keyboards, mice) 0.16 cuts the wrong boxes from 31 to 14 and still finds 26 of 39 labelled
    // objects; 0.25 finds only 20. The on screen slider changes it.
    const val APP_THRESHOLD = 0.16f
    const val NMS_IOU = 0.5f

    /**
     * Words OWL-ViT reads as something else. "mouse" means the animal to it: on 466 COCO images it found
     * 1 of 42 computer mice as "mouse" and 39 of 42 as "computer mouse". The label on screen keeps the
     * word the user typed; only the text prompt changes.
     */
    val PROMPT_ALIASES = mapOf("mouse" to "computer mouse")

    fun promptWord(word: String): String = PROMPT_ALIASES[word.trim().lowercase()] ?: word

    /** Row major [P, Q] sigmoid scores. classEmbeds is [P, D], each textEmbeds entry is [D]. */
    fun scores(classEmbeds: FloatArray, shift: FloatArray, scale: FloatArray, textEmbeds: List<FloatArray>, d: Int): FloatArray {
        val p = shift.size
        val q = textEmbeds.size
        require(classEmbeds.size == p * d) { "classEmbeds ${classEmbeds.size} != $p x $d" }
        val out = FloatArray(p * q)
        for (i in 0 until p) {
            val base = i * d
            for (j in 0 until q) {
                val t = textEmbeds[j]
                var dot = 0f
                for (k in 0 until d) dot += classEmbeds[base + k] * t[k]
                val logit = (dot + shift[i]) * scale[i]
                out[i * q + j] = sigmoid(logit)
            }
        }
        return out
    }

    fun sigmoid(x: Float): Float = (1.0 / (1.0 + exp(-x.toDouble()))).toFloat()

    /** L2 normalise in place (text embeddings from FP16 / INT8 towers drift off unit length). */
    fun normalize(v: FloatArray): FloatArray {
        var s = 0.0
        for (x in v) s += (x * x).toDouble()
        val n = (sqrt(s) + 1e-6).toFloat()
        for (i in v.indices) v[i] /= n
        return v
    }

    /**
     * One class per patch (best prompt), boxes cx, cy, w, h in 0..1 of the squashed input mapped to
     * the frame, class aware greedy NMS, best first, at most maxDet.
     */
    fun decode(scores: FloatArray, q: Int, boxes: FloatArray, frameW: Int, frameH: Int,
               conf: Float = DEPLOY_THRESHOLD, nmsIou: Float = NMS_IOU, maxDet: Int = 50): List<Detection> {
        val p = boxes.size / 4
        require(scores.size == p * q)
        val cand = ArrayList<Detection>()
        for (i in 0 until p) {
            var best = -1f
            var second = 0f
            var cls = 0
            for (j in 0 until q) {
                val s = scores[i * q + j]
                if (s > best) {
                    second = max(second, best)
                    best = s
                    cls = j
                } else if (s > second) {
                    second = s
                }
            }
            if (best < conf) continue
            val cx = boxes[i * 4] * frameW
            val cy = boxes[i * 4 + 1] * frameH
            val w = boxes[i * 4 + 2] * frameW
            val h = boxes[i * 4 + 3] * frameH
            cand.add(Detection(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, best, cls, max(second, 0f)))
        }
        return nms(cand, nmsIou, maxDet)
    }

    fun iou(a: Detection, b: Detection): Float {
        val ix = max(0f, min(a.x1, b.x1) - max(a.x0, b.x0))
        val iy = max(0f, min(a.y1, b.y1) - max(a.y0, b.y0))
        val inter = ix * iy
        val union = a.area + b.area - inter
        return if (union > 0f) inter / union else 0f
    }

    /** Class aware greedy NMS; ties keep the earlier candidate. */
    fun nms(dets: List<Detection>, iouThr: Float, maxDet: Int): List<Detection> {
        val order = dets.indices.sortedWith(compareByDescending<Int> { dets[it].score }.thenBy { it })
        val keep = ArrayList<Detection>()
        val removed = BooleanArray(dets.size)
        for (oi in order.indices) {
            val i = order[oi]
            if (removed[i]) continue
            keep.add(dets[i])
            if (keep.size >= maxDet) break
            for (oj in oi + 1 until order.size) {
                val j = order[oj]
                if (!removed[j] && dets[j].cls == dets[i].cls && iou(dets[i], dets[j]) > iouThr) removed[j] = true
            }
        }
        return keep
    }
}
