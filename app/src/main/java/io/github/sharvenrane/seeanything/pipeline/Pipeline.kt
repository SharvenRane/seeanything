package io.github.sharvenrane.seeanything.pipeline

import android.content.Context
import android.graphics.Bitmap
import io.github.sharvenrane.seeanything.core.ClipTokenizer
import io.github.sharvenrane.seeanything.core.Detection
import io.github.sharvenrane.seeanything.core.ImagePrep
import io.github.sharvenrane.seeanything.core.LatencyStats
import io.github.sharvenrane.seeanything.core.MaskPost
import io.github.sharvenrane.seeanything.core.OwlPost
import io.github.sharvenrane.seeanything.core.TextCache
import io.github.sharvenrane.seeanything.runtime.Backend
import io.github.sharvenrane.seeanything.runtime.LiteRtModel
import io.github.sharvenrane.seeanything.runtime.NpuPerf
import java.io.File

/** Where the exported files live on the device and which precision each backend loads by default. */
class ModelStore(val dir: File) {
    fun file(graph: String, variant: String) = File(dir, "${graph}_$variant.tflite")

    /** Graph -> file variant for a recipe name (see RECIPES). */
    fun recipe(name: String): Map<String, String> = RECIPES[name] ?: GRAPHS.associateWith { name }

    fun missing(recipe: String): List<String> =
        recipe(recipe).map { (g, v) -> file(g, v) }.filter { !it.exists() }.map { it.name }

    companion object {
        val GRAPHS = listOf("owl_image", "owl_text", "sam_encoder", "sam_decoder")

        /**
         * Mixed precision recipes found by the drift report (docs/STATUS.md): the text tower runs once per
         * word, so it stays FP16; the MobileSAM decoder breaks under static INT8 and stays FP16; the w8a8
         * MobileSAM encoder fails (a DIV whose quantized divisor is zero) and the w8a16 one fails in the QNN
         * delegate, so the w8a8 recipe (OWL-ViT image tower w8a8, the rest FP16) is the one that runs fully on
         * the Snapdragon 8 Gen 3 NPU.
         */
        val RECIPES = mapOf(
            "w8a16" to mapOf("owl_image" to "w8a16", "owl_text" to "fp16", "sam_encoder" to "w8a16", "sam_decoder" to "fp16"),
            "w8a8" to mapOf("owl_image" to "w8a8", "owl_text" to "fp16", "sam_encoder" to "fp16", "sam_decoder" to "fp16"),
        )
        fun defaultVariant(b: Backend) = when (b) {
            // FP16 everywhere: on the S24 NPU (AI Hub) the detector takes 24.4 ms with 0 hard flips in 30
            // images, while the w8a8 detector (9.7 ms) changed 28 of 30 answers; see docs/STATUS.md
            Backend.NPU -> "fp16"
            Backend.GPU -> "fp16"
            Backend.CPU -> "int8dyn"
        }
        fun of(ctx: Context) = ModelStore(File(ctx.getExternalFilesDir(null), "models"))
    }
}

data class Outline(val det: Detection, val points: FloatArray)

data class FrameResult(
    val frameW: Int, val frameH: Int,
    val words: List<String>,
    val detections: List<Detection>,
    val outlines: List<Outline>,
    val stageMs: Map<String, Double>,
    val totalMs: Double,
    val wordsVersion: Int,
)

/** Open vocabulary detector backends. OWL-ViT is the default; YOLOE is an optional user download. */
interface Detector {
    val description: String
}

/**
 * The live pipeline: OWL-ViT image tower every frame, text tower once per new word (cached), the
 * prompt head in Kotlin, then MobileSAM masks for the top K boxes. Single threaded by design: the
 * caller owns one inference thread.
 */
class Pipeline(
    ctx: Context,
    val store: ModelStore,
    val backend: Backend,
    val variant: String,
    val npuPerf: NpuPerf = NpuPerf.BURST,
    private val tokenizer: ClipTokenizer,
    private val prompt: String = "a photo of a {}",
    var masksOn: Boolean = true,
    var maxMasks: Int = 4,
    var maskEvery: Int = 1, // run the mask encoder on every Nth frame; in between the last outlines are kept
    val stats: LatencyStats = LatencyStats(),
) : Detector, AutoCloseable {
    override val description get() = "OWL-ViT B/32 + MobileSAM, $variant, requested $backend, htp $npuPerf"

    private val files = store.recipe(variant)
    val owlImage = LiteRtModel.load(ctx, store.file("owl_image", files.getValue("owl_image")).path, backend, npuPerf = npuPerf)
    val owlText = LiteRtModel.load(ctx, store.file("owl_text", files.getValue("owl_text")).path, backend, npuPerf = npuPerf)
    val samEncoder = LiteRtModel.load(ctx, store.file("sam_encoder", files.getValue("sam_encoder")).path, backend, npuPerf = npuPerf)
    val samDecoder = LiteRtModel.load(ctx, store.file("sam_decoder", files.getValue("sam_decoder")).path, backend, npuPerf = npuPerf)

    private val cache = TextCache()
    @Volatile private var words: List<String> = emptyList()
    @Volatile private var embeds: List<FloatArray> = emptyList()
    @Volatile var wordsVersion = 0
        private set

    private val owlBuf = FloatArray(ImagePrep.OWL_SIZE * ImagePrep.OWL_SIZE * 3)
    private val samBuf = FloatArray(ImagePrep.SAM_SIZE * ImagePrep.SAM_SIZE * 3)

    fun activeBackends(): Map<String, String> = mapOf(
        "owl_image" to owlImage.active.name, "owl_text" to owlText.active.name,
        "sam_encoder" to samEncoder.active.name, "sam_decoder" to samDecoder.active.name,
    )

    fun loadMs(): Map<String, Double> = mapOf(
        "owl_image" to owlImage.loadMs, "owl_text" to owlText.loadMs,
        "sam_encoder" to samEncoder.loadMs, "sam_decoder" to samDecoder.loadMs,
    )

    /** Encode new words (cached ones are free). Returns ms spent in the text tower. Call on the inference thread. */
    fun setWords(newWords: List<String>): Double {
        var ms = 0.0
        val out = ArrayList<FloatArray>()
        for (w in newWords) {
            val hit = cache.get(w)
            if (hit != null) {
                out.add(hit)
                continue
            }
            val ids = tokenizer.encode(prompt.replace("{}", w))
            owlText.setInt(0, ids)
            val t = owlText.run()
            ms += t
            stats.add("text_encode", t)
            val e = OwlPost.normalize(owlText.outFloat(0))
            cache.put(w, e)
            out.add(e)
        }
        words = newWords
        embeds = out
        wordsVersion++
        return ms
    }

    fun process(frame: Bitmap): FrameResult {
        val t0 = System.nanoTime()
        val st = LinkedHashMap<String, Double>()
        fun mark(k: String, since: Long): Long {
            val now = System.nanoTime()
            val ms = (now - since) / 1e6
            st[k] = (st[k] ?: 0.0) + ms
            stats.add(k, ms)
            return now
        }
        val w = frame.width
        val h = frame.height
        val curWords = words
        val curEmbeds = embeds
        val ver = wordsVersion

        var t = System.nanoTime()
        val owlBmp = Bitmap.createScaledBitmap(frame, ImagePrep.OWL_SIZE, ImagePrep.OWL_SIZE, true)
        val px = IntArray(ImagePrep.OWL_SIZE * ImagePrep.OWL_SIZE)
        owlBmp.getPixels(px, 0, ImagePrep.OWL_SIZE, 0, 0, ImagePrep.OWL_SIZE, ImagePrep.OWL_SIZE)
        if (owlBmp !== frame) owlBmp.recycle()
        ImagePrep.argbToNhwc(px, ImagePrep.OWL_SIZE, ImagePrep.OWL_SIZE, owlBuf)
        owlImage.setFloat(0, owlBuf)
        t = mark("owl_preprocess", t)
        owlImage.run()
        t = mark("owl_image", t)

        var dets = emptyList<Detection>()
        if (curEmbeds.isNotEmpty()) {
            val ce = owlImage.outFloat(0)
            val shift = owlImage.outFloat(1)
            val scale = owlImage.outFloat(2)
            val boxes = owlImage.outFloat(3)
            val sc = OwlPost.scores(ce, shift, scale, curEmbeds, ce.size / shift.size)
            dets = OwlPost.decode(sc, curEmbeds.size, boxes, w, h)
        }
        t = mark("owl_head", t)

        frameNo++
        val maskFrame = maskEvery <= 1 || frameNo % maskEvery == 0L
        val outlines = ArrayList<Outline>()
        if (masksOn && !maskFrame) outlines.addAll(lastOutlines)
        if (masksOn && maskFrame && dets.isNotEmpty()) {
            val plan = ImagePrep.samPlan(w, h)
            val sBmp = Bitmap.createScaledBitmap(frame, plan.newW, plan.newH, true)
            val spx = IntArray(plan.newW * plan.newH)
            sBmp.getPixels(spx, 0, plan.newW, 0, 0, plan.newW, plan.newH)
            if (sBmp !== frame) sBmp.recycle()
            ImagePrep.samInput(spx, plan.newW, plan.newH, samBuf)
            samEncoder.setFloat(0, samBuf)
            t = mark("sam_preprocess", t)
            samEncoder.run()
            val emb = samEncoder.outFloat(0)
            t = mark("sam_encoder", t)
            for (d in dets.take(maxMasks)) {
                samDecoder.setFloat(0, emb)
                samDecoder.setFloat(1, ImagePrep.boxToSam(d, plan.scale))
                val td = System.nanoTime()
                samDecoder.run()
                val logits = samDecoder.outFloat(0)
                mark("sam_decoder_per_object", td)
                val tp = System.nanoTime()
                outlines.add(Outline(d, MaskPost.outline(logits, w, h, plan.scale)))
                mark("outline", tp)
            }
            t = System.nanoTime()
        }
        if (maskFrame) lastOutlines = outlines
        val total = (System.nanoTime() - t0) / 1e6
        stats.add("frame_total", total)
        return FrameResult(w, h, curWords, dets, outlines, st, total, ver)
    }

    private var frameNo = 0L
    private var lastOutlines: List<Outline> = emptyList()

    override fun close() {
        owlImage.close(); owlText.close(); samEncoder.close(); samDecoder.close()
    }
}

/**
 * Optional fast path: YOLOE seg with an embedding output head and the MobileCLIP text encoder.
 * Never bundled (YOLOE is AGPL 3.0, MobileCLIP weights are research only). Stub until a user
 * chooses to download it; see MODELS.md.
 */
class YoloeDetector : Detector {
    override val description = "YOLOE seg (optional, user downloaded, AGPL). Not installed."
    fun available(): Boolean = false
}
