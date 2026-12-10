package io.github.sharvenrane.seeanything.pipeline

import android.content.Context
import android.graphics.Bitmap
import io.github.sharvenrane.seeanything.core.BoxHold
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
    fun file(stem: String) = File(dir, "$stem.tflite")

    /** Role -> file stem for a recipe name (see RECIPES); a plain precision name means role_precision for all four. */
    fun recipe(name: String): Map<String, String> = RECIPES[name] ?: GRAPHS.associateWith { "${it}_$name" }

    fun missing(recipe: String): List<String> =
        recipe(recipe).values.map { file(it) }.filter { !it.exists() }.map { it.name }

    companion object {
        // roles; the two mask roles hold MobileSAM (sam_*) or EdgeTAM (edgetam_*) files
        val GRAPHS = listOf("owl_image", "owl_text", "sam_encoder", "sam_decoder")

        // the EdgeTAM decoder file the edgetam recipe loads: one box per call with the image predictor's dynamic
        // multimask switch, 5.50 ms fully on the S24 NPU (AI Hub). The 4 box exports took 49 ms per call, or failed to
        // invoke with the switch, so a single box decoder called once per object is the fast path on the HTP.
        const val EDGETAM_DECODER = "edgetam_decoder_fp16d"

        /**
         * Mixed precision recipes found by the drift report (docs/STATUS.md): the text tower runs once per
         * word, so it stays FP16; the MobileSAM decoder breaks under static INT8 and stays FP16; the w8a8
         * MobileSAM encoder fails (a DIV whose quantized divisor is zero) and the w8a16 one fails in the QNN
         * delegate, so the w8a8 recipe (OWL-ViT image tower w8a8, the rest FP16) is the one that runs fully on
         * the Snapdragon 8 Gen 3 NPU.
         */
        val RECIPES = mapOf(
            "w8a16" to roles("owl_image_w8a16", "owl_text_fp16", "sam_encoder_w8a16", "sam_decoder_fp16"),
            "w8a8" to roles("owl_image_w8a8", "owl_text_fp16", "sam_encoder_fp16", "sam_decoder_fp16"),
            // EXPERIMENTAL, does not run on the S24 NPU under LiteRT: the byte input graphs fail to compile there
            // (their int8 to float CAST is not taken by the Qualcomm plugin and CPU fallback is disabled).
            // FP16 weights with byte pixel inputs (int8 holding byte minus 128, scaled inside the graph): the phone
            // writes 1.8 MB of bytes per frame instead of 7 MB of floats; CPU check against the float input graphs:
            // class embedding cosine 0.9999999, mask IoU 0.9997 (toolkit export_fast)
            // MobileSAM keeps its single box decoder: the 4 box export (sam_decoder_fp16b4, identical masks) took
            // 46.9 ms per call on the S24 NPU versus 4.05 ms for one box, so batching does not pay on the HTP;
            // the embedding is still written once per mask frame. The MobileSAM fallback that runs is variant fp16.
            "fp16i8" to roles("owl_image_fp16i8", "owl_text_fp16", "sam_encoder_fp16i8", "sam_decoder_fp16"),
            // EdgeTAM image mode for masks (Apache 2.0 code and checkpoint): mean mask IoU against COCO ground
            // truth 0.830 versus 0.816 for MobileSAM on the same 43 boxes (CPU), see docs/STATUS.md
            // Float pixel inputs like the fp16 recipe, packed into reused float buffers on the camera thread.
            "edgetam" to roles("owl_image_fp16", "owl_text_fp16", "edgetam_encoder_fp16", EDGETAM_DECODER),
        )
        fun defaultVariant(b: Backend) = when (b) {
            // FP16 everywhere: on the S24 NPU (AI Hub) the detector takes 24.4 ms with 0 hard flips in 30
            // images, while the w8a8 detector (9.7 ms) changed 28 of 30 answers; see docs/STATUS.md
            // NPU default since the speed fixes (2026-11-23): the fp16 OWL-ViT graphs plus EdgeTAM masks, all float
            // input; MobileSAM stays available as variant=fp16, the byte input graphs as variant=fp16i8 (experimental)
            Backend.NPU -> "edgetam"
            Backend.GPU -> "fp16"
            Backend.CPU -> "int8dyn"
        }
        private fun roles(vararg stems: String) = GRAPHS.zip(stems).toMap()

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
 * One prepared frame: the model inputs already packed (bytes through a lookup table for int8 image
 * inputs, floats otherwise), so the inference thread only writes them into the tensors and runs.
 */
class Prepared internal constructor(owlBytes: Boolean, private val samBytes: Boolean) {
    var frameW = 0
    var frameH = 0
    var prepareMs = 0.0
    /** true when the mask encoder input is packed in this frame */
    var hasSam = false
    var samPlan: ImagePrep.SamPlan? = null
    // frame pixels to the mask model frame: equal for MobileSAM (longest side to 1024), per axis for EdgeTAM (squash)
    var samSx = 1f
    var samSy = 1f
    internal val owl8: ByteArray? = if (owlBytes) ByteArray(OWL_N * 3) else null
    internal val owlF: FloatArray? = if (owlBytes) null else FloatArray(OWL_N * 3)
    // mask encoder buffers are allocated on the first mask frame (none at all with masks off)
    internal val sam8: ByteArray? by lazy { if (samBytes) ByteArray(SAM_N * 3) else null }
    internal val samF: FloatArray? by lazy { if (samBytes) null else FloatArray(SAM_N * 3) }

    private companion object {
        const val OWL_N = ImagePrep.OWL_SIZE * ImagePrep.OWL_SIZE
        const val SAM_N = ImagePrep.SAM_SIZE * ImagePrep.SAM_SIZE
    }
}

/**
 * The live pipeline: OWL-ViT image tower every frame, text tower once per new word (cached), the
 * prompt head in Kotlin, then box prompted masks for the top K boxes. Work is split in two halves:
 * prepare (CPU: one bitmap step per input and the pixel packing) and infer (tensor writes, NPU runs,
 * head, masks). Call prepare from one thread and infer from one thread (they may be the same one).
 */
class Pipeline(
    private val ctx: Context,
    val store: ModelStore,
    val backend: Backend,
    val variant: String,
    val npuPerf: NpuPerf = NpuPerf.SUSTAINED,
    private val tokenizer: ClipTokenizer,
    private val prompt: String = "a photo of a {}",
    @Volatile var masksOn: Boolean = true,
    var maxMasks: Int = 4,
    @Volatile var maskEvery: Int = 1, // run the mask encoder on every Nth frame; in between the last outlines are kept
    val stats: LatencyStats = LatencyStats(),
    @Volatile var minScore: Float = OwlPost.APP_THRESHOLD, // boxes below this are not drawn or masked
    holdFrames: Int = 2, // live camera: keep a lost box this many frames; 0 for unrelated still images
) : Detector, AutoCloseable {
    override val description get() = "OWL-ViT B/32 + ${if (edgetam) "EdgeTAM" else "MobileSAM"}, $variant, requested $backend, htp $npuPerf"

    private val files = store.recipe(variant)
    private val hold = BoxHold(maxAge = holdFrames)
    // The HTP mode is fixed for the life of the pipeline: LiteRT 2.4.0 takes Qualcomm options only at create,
    // and on the S24+ a create with another mode compiled every graph again (23 s, native heap up by about
    // 700 MB in the 2026-11-23 soak). The thermal policy changes the amount of work instead.
    val owlImage = load("owl_image", npuPerf)
    val owlText = load("owl_text", npuPerf)
    val samEncoder = load("sam_encoder", npuPerf)
    val samDecoder = load("sam_decoder", npuPerf)

    private fun load(role: String, perf: NpuPerf) =
        LiteRtModel.load(ctx, store.file(files.getValue(role)).path, backend, npuPerf = perf)

    private val owlLut = owlImage.pixelLut(0)
    private val samLut = samEncoder.pixelLut(0)
    /** EdgeTAM (SAM 2 image mode: squash to 1024, three feature maps) instead of MobileSAM in the mask roles. */
    val edgetam = files.getValue("sam_encoder").startsWith("edgetam_")
    // the box is the decoder's last input; the ones before it are the encoder outputs, matched by shape
    private val boxInput = samDecoder.inputCount - 1
    private val featureFor: IntArray = IntArray(boxInput) { k ->
        val want = samDecoder.inputShape(k)
        (0 until samEncoder.outputCount).firstOrNull { o -> want != null && samEncoder.outputShape(o)?.contentEquals(want) == true } ?: k
    }
    /** Boxes per decoder call: 4 for the batched export (box input [4, 4]), 1 for the single box one ([1, 4]). */
    val decoderBatch: Int = samDecoder.inputShape(boxInput)?.takeIf { it.size == 2 && it[1] == 4 }?.get(0)?.coerceAtLeast(1) ?: 1
    private val boxBuf = FloatArray(decoderBatch * 4)

    private val cache = TextCache()
    @Volatile private var words: List<String> = emptyList()
    @Volatile private var embeds: List<FloatArray> = emptyList()
    @Volatile var wordsVersion = 0
        private set

    // prepare side state (owned by the preparing thread)
    private val owlScaler = FrameScaler()
    private val samScaler = FrameScaler()
    // infer side mask cadence; read by prepare to decide whether to pack the mask encoder input
    @Volatile private var wantSam = true
    /** When above 0: masks by time instead of frame count, every maskIntervalMs and right after a word change. */
    @Volatile var maskIntervalMs: Long = 0
    private var lastMaskMs = 0.0
    private var lastMaskWords = -1
    private var framesSinceMask = 0
    private var lastOutlines: List<Outline> = emptyList()

    fun activeBackends(): Map<String, String> = mapOf(
        "owl_image" to owlImage.active.name, "owl_text" to owlText.active.name,
        "sam_encoder" to samEncoder.active.name, "sam_decoder" to samDecoder.active.name,
    )

    fun loadMs(): Map<String, Double> = mapOf(
        "owl_image" to owlImage.loadMs, "owl_text" to owlText.loadMs,
        "sam_encoder" to samEncoder.loadMs, "sam_decoder" to samDecoder.loadMs,
    )

    /** Input packing per image graph, for the bench JSON. */
    fun inputPaths(): Map<String, String> = mapOf(
        "owl_image" to if (owlLut != null) "int8_lut" else "float",
        "sam_encoder" to if (samLut != null) "int8_lut" else "float",
    )

    fun newPrepared() = Prepared(owlLut != null, samLut != null)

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
            val ids = tokenizer.encode(prompt.replace("{}", OwlPost.promptWord(w)))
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

    /**
     * CPU half: rotate the source upright and scale it straight into each model input, then pack. The mask
     * encoder input is only packed when the next processed frame may need masks.
     */
    fun prepare(src: Bitmap, rotation: Int, into: Prepared): Prepared {
        val t0 = System.nanoTime()
        val (w, h) = owlScaler.upright(src.width, src.height, rotation)
        into.frameW = w
        into.frameH = h
        val n = ImagePrep.OWL_SIZE
        val px = owlScaler.pixels(src, rotation, n, n)
        if (owlLut != null) ImagePrep.argbToInt8(px, n * n, owlLut, into.owl8!!)
        else ImagePrep.argbToNhwc(px, n, n, into.owlF!!)
        into.hasSam = masksOn && wantSam
        if (into.hasSam && edgetam) {
            // SAM 2 transforms: plain squash to 1024 x 1024, no padding
            val s = ImagePrep.SAM_SIZE
            into.samSx = s.toFloat() / w
            into.samSy = s.toFloat() / h
            val spx = samScaler.pixels(src, rotation, s, s)
            if (samLut != null) ImagePrep.argbToInt8(spx, s * s, samLut, into.sam8!!)
            else ImagePrep.argbToNhwc(spx, s, s, into.samF!!)
        } else if (into.hasSam) {
            val plan = ImagePrep.samPlan(w, h)
            into.samPlan = plan
            into.samSx = plan.scale
            into.samSy = plan.scale
            val spx = samScaler.pixels(src, rotation, plan.newW, plan.newH)
            if (samLut != null) ImagePrep.samInputInt8(spx, plan.newW, plan.newH, samLut, into.sam8!!)
            else ImagePrep.samInput(spx, plan.newW, plan.newH, into.samF!!)
        }
        into.prepareMs = (System.nanoTime() - t0) / 1e6
        stats.add("prepare", into.prepareMs)
        return into
    }

    /** Model half: write the packed inputs, run the detector, the head and (on mask frames) the masks. */
    fun infer(f: Prepared): FrameResult {
        val t0 = System.nanoTime()
        val st = LinkedHashMap<String, Double>()
        fun mark(k: String, since: Long): Long {
            val now = System.nanoTime()
            val ms = (now - since) / 1e6
            st[k] = (st[k] ?: 0.0) + ms
            stats.add(k, ms)
            return now
        }
        val w = f.frameW
        val h = f.frameH
        val curWords = words
        val curEmbeds = embeds
        val ver = wordsVersion

        var t = System.nanoTime()
        val owl8 = f.owl8
        if (owl8 != null) owlImage.setInt8(0, owl8) else owlImage.setFloat(0, f.owlF!!)
        t = mark("owl_preprocess", t)
        owlImage.run()
        t = mark("owl_image", t)
        if (!owlImage.lastNativeMs.isNaN()) stats.add("owl_image_native", owlImage.lastNativeMs)

        var dets = emptyList<Detection>()
        if (curEmbeds.isNotEmpty()) {
            val ce = owlImage.outFloat(0)
            val shift = owlImage.outFloat(1)
            val scale = owlImage.outFloat(2)
            val boxes = owlImage.outFloat(3)
            val sc = OwlPost.scores(ce, shift, scale, curEmbeds, ce.size / shift.size)
            dets = OwlPost.decode(sc, curEmbeds.size, boxes, w, h, conf = minScore)
        }
        dets = hold.update(dets, wordsVersion)
        t = mark("owl_head", t)

        val outlines = ArrayList<Outline>()
        val maskNow = masksOn && f.hasSam && dets.isNotEmpty()
        // frames without a packed mask input keep the last outlines; a mask frame with no boxes clears them
        if (masksOn && !f.hasSam) outlines.addAll(lastOutlines)
        if (masksOn && f.hasSam && dets.isEmpty()) lastOutlines = emptyList()
        if (maskNow) {
            val sx = f.samSx
            val sy = f.samSy
            val sam8 = f.sam8
            if (sam8 != null) samEncoder.setInt8(0, sam8) else samEncoder.setFloat(0, f.samF!!)
            t = mark("sam_preprocess", t)
            samEncoder.run()
            // MobileSAM: one embedding; EdgeTAM: the embedding plus two high resolution feature maps
            val feats = Array(samEncoder.outputCount) { samEncoder.outFloat(it) }
            t = mark("sam_encoder", t)
            // written once per mask frame; the decoder never changes its inputs, so every box call reuses them
            for (k in 0 until boxInput) samDecoder.setFloat(k, feats[featureFor[k]])
            t = mark("sam_decoder_write", t)
            for (chunk in dets.take(maxMasks).chunked(decoderBatch)) {
                java.util.Arrays.fill(boxBuf, 0f)
                for (k in 0 until decoderBatch) {
                    // padded rows get a 1 pixel box; their masks are computed and ignored
                    val o = k * 4
                    if (k < chunk.size) {
                        val d = chunk[k]
                        boxBuf[o] = d.x0 * sx; boxBuf[o + 1] = d.y0 * sy
                        boxBuf[o + 2] = d.x1 * sx; boxBuf[o + 3] = d.y1 * sy
                    } else {
                        boxBuf[o + 2] = 1f; boxBuf[o + 3] = 1f
                    }
                }
                samDecoder.setFloat(boxInput, boxBuf)
                val td = System.nanoTime()
                samDecoder.run()
                val logits = samDecoder.outFloat(0)
                val callMs = (System.nanoTime() - td) / 1e6
                stats.add("sam_decoder_call", callMs)
                st["sam_decoder"] = (st["sam_decoder"] ?: 0.0) + callMs
                // per object cost of this call, the number the deep check grades (8 ms or less)
                repeat(chunk.size) { stats.add("sam_decoder_per_object", callMs / chunk.size) }
                val tp = System.nanoTime()
                chunk.forEachIndexed { k, d ->
                    val off = k * MaskPost.LOW * MaskPost.LOW
                    val pts = if (edgetam) MaskPost.outlineSquashed(logits, w, h, off)
                    else MaskPost.outline(logits, w, h, f.samPlan!!.scale, off)
                    outlines.add(Outline(d, pts))
                }
                mark("outline", tp)
            }
            lastOutlines = outlines
            framesSinceMask = 0
            lastMaskMs = System.nanoTime() / 1e6
            lastMaskWords = ver
        } else {
            framesSinceMask++
        }
        val every = maskIntervalMs
        wantSam = if (every > 0) System.nanoTime() / 1e6 - lastMaskMs >= every || wordsVersion != lastMaskWords
        else maskEvery <= 1 || framesSinceMask + 1 >= maskEvery
        val total = (System.nanoTime() - t0) / 1e6
        stats.add("frame_total", total)
        return FrameResult(w, h, curWords, dets, outlines, st, total, ver)
    }

    private val localPrepared by lazy { newPrepared() }

    /** Both halves on the calling thread (image loop, self test). */
    fun process(frame: Bitmap, rotation: Int = 0): FrameResult = infer(prepare(frame, rotation, localPrepared))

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
