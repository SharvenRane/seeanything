package io.github.sharvenrane.seeanything

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.os.Bundle
import android.util.Log
import android.util.Size
import android.view.Gravity
import android.view.KeyEvent
import android.view.ViewGroup
import android.view.inputmethod.EditorInfo
import android.widget.CheckBox
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import io.github.sharvenrane.seeanything.bench.BenchConfig
import io.github.sharvenrane.seeanything.bench.BenchRecorder
import io.github.sharvenrane.seeanything.core.ClipTokenizer
import io.github.sharvenrane.seeanything.core.FpsMeter
import io.github.sharvenrane.seeanything.core.TextCache
import io.github.sharvenrane.seeanything.pipeline.FrameResult
import io.github.sharvenrane.seeanything.pipeline.ModelStore
import io.github.sharvenrane.seeanything.pipeline.Pipeline
import io.github.sharvenrane.seeanything.runtime.Backend
import io.github.sharvenrane.seeanything.runtime.NpuPerf
import io.github.sharvenrane.seeanything.ui.OverlayView
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference

/**
 * Intent extras (all optional):
 *   backend      npu | gpu | cpu                 (default npu, falls back npu -> gpu -> cpu)
 *   npu_perf     burst | sustained | high | default   (HTP power mode, default burst)
 *   variant      fp32 | fp16 | int8dyn | w8a16 | w8a8   (default by backend, see ModelStore)
 *   words        comma separated words            (default "cup")
 *   source       camera | images                  (images = loop over the jpg and png files in files/frames)
 *   masks        true | false                     (default true)
 *   max_masks    int                              (default 4)
 *   mask_every   int: mask encoder on every Nth frame (default 1)
 *   bench        true to run a scripted benchmark and write files/bench/<tag>.json
 *   duration_s, switch_every_s, switch_words ("cup|banana|scissors,keys"), warmup_s, tag
 *   selftest     true: run every frame once, write files/bench/selftest.json, finish
 */
class MainActivity : AppCompatActivity() {
    private lateinit var overlay: OverlayView
    private lateinit var preview: PreviewView
    private lateinit var input: EditText
    private val infer: ExecutorService = Executors.newSingleThreadExecutor { Thread(it, "seeanything-infer") }
    private var pipeline: Pipeline? = null
    private val pendingWords = AtomicReference<List<String>?>(null)
    private val fps = FpsMeter()
    private var bench: BenchRecorder? = null
    @Volatile private var running = true
    private var switchT0 = 0L
    private var switchTextMs = 0.0
    private var switchWaitVersion = -1

    private val args by lazy { intent.extras ?: Bundle() }
    private val backend by lazy { Backend.parse(args.getString("backend") ?: "npu") }
    private val variant by lazy { args.getString("variant") ?: ModelStore.defaultVariant(backend) }
    private val source by lazy { args.getString("source") ?: "camera" }
    private val npuPerf by lazy { NpuPerf.parse(args.getString("npu_perf")) }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // the app must own these folders, or files pushed over adb are not listable by it
        for (d in listOf("models", "frames", "bench")) File(getExternalFilesDir(null), d).mkdirs()
        if (args.getBoolean("prepare", false)) {
            Log.i(TAG, "SEEANYTHING_PREPARED ${getExternalFilesDir(null)}")
            finish()
            return
        }
        buildUi()
        val words = TextCache.parseWords(args.getString("words") ?: "cup")
        input.setText(words.joinToString(", "))
        infer.execute { initPipeline(words) }
    }

    private fun buildUi() {
        val root = FrameLayout(this)
        preview = PreviewView(this)
        overlay = OverlayView(this)
        root.addView(preview, FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT))
        root.addView(overlay, FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT))
        val bar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setBackgroundColor(0x99000000.toInt())
            setPadding(16, 48, 16, 8)
        }
        input = EditText(this).apply {
            hint = getString(R.string.hint_words)
            setTextColor(Color.WHITE)
            setHintTextColor(Color.LTGRAY)
            isSingleLine = true
            imeOptions = EditorInfo.IME_ACTION_DONE
            setOnEditorActionListener { v, actionId, ev ->
                if (actionId == EditorInfo.IME_ACTION_DONE || ev?.keyCode == KeyEvent.KEYCODE_ENTER) {
                    requestWords(TextCache.parseWords(v.text.toString()))
                    true
                } else false
            }
        }
        val masks = CheckBox(this).apply {
            text = "masks"
            setTextColor(Color.WHITE)
            isChecked = args.getBoolean("masks", true)
            setOnCheckedChangeListener { _, on -> pipeline?.masksOn = on }
        }
        bar.addView(input, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        bar.addView(masks)
        root.addView(bar, FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP))
        setContentView(root)
    }

    private fun requestWords(words: List<String>) {
        if (words.isEmpty()) return
        pendingWords.set(words)
    }

    private fun applyPendingWords(p: Pipeline) {
        val w = pendingWords.getAndSet(null) ?: return
        switchT0 = System.nanoTime()
        switchTextMs = p.setWords(w)
        switchWaitVersion = p.wordsVersion
    }

    private fun initPipeline(words: List<String>) {
        val store = ModelStore.of(this)
        val missing = store.missing(variant)
        if (missing.isNotEmpty()) {
            fail("missing model files in ${store.dir}: $missing (push them with spike/push_models.sh)")
            return
        }
        try {
            val dir = "tokenizer"
            val tok = ClipTokenizer.fromText(assets.open("$dir/vocab.json").bufferedReader().readText(),
                assets.open("$dir/merges.txt").bufferedReader().readText())
            val p = Pipeline(this, store, backend, variant, npuPerf = npuPerf, tokenizer = tok, masksOn = args.getBoolean("masks", true),
                maxMasks = args.getInt("max_masks", 4), maskEvery = args.getInt("mask_every", 1))
            pipeline = p
            val textMs = p.setWords(words)
            Log.i(TAG, "pipeline ready: ${p.description}, active ${p.activeBackends()}, load ms ${p.loadMs()}, first words $textMs ms")
            if (args.getBoolean("bench", false)) {
                val sw = (args.getString("switch_words") ?: "cup|banana|scissors|keys,phone|book|dog")
                    .split('|').map { it.trim() }.filter { it.isNotEmpty() }
                bench = BenchRecorder(this, BenchConfig(true, args.getInt("duration_s", 60), args.getInt("switch_every_s", 15),
                    sw, args.getInt("warmup_s", 5), args.getString("tag") ?: "bench_${backend.name.lowercase()}_$variant"), p.stats)
            }
            if (args.getBoolean("selftest", false)) {
                selfTest(p, words)
                return
            }
            if (source == "images") runOnUiThread { overlay.fillCenter = false }.also { imageLoop(p) }
            else runOnUiThread { startCamera() }
        } catch (e: Throwable) {
            fail("pipeline init failed: ${e.javaClass.simpleName}: ${e.message}", e)
        }
    }

    private fun frames(): List<File> =
        File(getExternalFilesDir(null), "frames").listFiles { f -> f.name.endsWith(".jpg") || f.name.endsWith(".png") }
            ?.sortedBy { it.name } ?: emptyList()

    private fun imageLoop(p: Pipeline) {
        val files = frames()
        if (files.isEmpty()) {
            fail("source=images but no files in ${File(getExternalFilesDir(null), "frames")}")
            return
        }
        val bitmaps = files.map { BitmapFactory.decodeFile(it.path) }
        var i = 0
        while (running) {
            handleFrame(p, bitmaps[i % bitmaps.size], 0, showFrame = true)
            i++
            if (bench?.let { checkBench(it, p) } == true) break
        }
    }

    private fun handleFrame(p: Pipeline, bmp: Bitmap, rotation: Int, showFrame: Boolean) {
        applyPendingWords(p)
        val r = try {
            p.process(bmp, rotation)
        } catch (e: Throwable) {
            Log.e(TAG, "frame failed", e)
            bench?.errors?.put("${e.javaClass.simpleName}: ${e.message}")
            return
        }
        if (switchWaitVersion >= 0 && r.wordsVersion >= switchWaitVersion) {
            val ms = (System.nanoTime() - switchT0) / 1e6
            Log.i(TAG, "word switch to ${r.words}: text ${"%.1f".format(switchTextMs)} ms, first frame after $ms ms")
            bench?.onWordSwitch(r.words, switchTextMs, ms)
            switchWaitVersion = -1
        }
        val f = fps.tick(System.currentTimeMillis())
        bench?.onFrame(r)
        overlay.show(r, if (showFrame) bmp else null, hud(p, r, f))
        if (bench == null && r.detections.isNotEmpty() && (System.currentTimeMillis() / 1000) % 5 == 0L) {
            Log.d(TAG, "frame: ${r.detections.size} detections, ${r.outlines.size} outlines, ${"%.1f".format(r.totalMs)} ms")
        }
    }

    private fun hud(p: Pipeline, r: FrameResult, f: Double): List<String> {
        val act = p.activeBackends().values.toSet().joinToString("+")
        return listOf(
            "${"%.1f".format(f)} fps  ${"%.0f".format(r.totalMs)} ms/frame",
            "$act  $variant  offline",
            r.stageMs.entries.joinToString("  ") { "${it.key.removePrefix("owl_").removePrefix("sam_")} ${"%.0f".format(it.value)}" },
            "words: ${r.words.joinToString(", ")}  found ${r.detections.size}",
        )
    }

    /** Returns true when the benchmark is finished. */
    private fun checkBench(b: BenchRecorder, p: Pipeline): Boolean {
        val t = b.elapsedS()
        if (b.cfg.switchEveryS > 0 && b.cfg.switchWords.isNotEmpty()) {
            val slot = (t / b.cfg.switchEveryS).toInt()
            if (slot > lastSlot) {
                lastSlot = slot
                pendingWords.set(TextCache.parseWords(b.cfg.switchWords[slot % b.cfg.switchWords.size]))
            }
        }
        if (t < b.cfg.durationS) return false
        val extra = JSONObject()
            .put("backend_requested", backend.name).put("npu_perf", npuPerf.name.lowercase()).put("variant", variant).put("source", source)
            .put("active_backends", JSONObject(p.activeBackends())).put("load_ms", JSONObject(p.loadMs()))
            .put("fallback_notes", JSONArray(listOf(p.owlImage, p.owlText, p.samEncoder, p.samDecoder).flatMap { m -> m.fallbackLog.map { "${m.name}: $it" } }))
            .put("input_paths", JSONObject(p.inputPaths())).put("decoder_batch", p.decoderBatch)
            .put("masks", p.masksOn).put("max_masks", p.maxMasks).put("mask_every", p.maskEvery)
        val f = b.write(extra)
        Log.i(TAG, "SEEANYTHING_BENCH_DONE ${f.path}")
        running = false
        runOnUiThread { finish() }
        return true
    }

    private var lastSlot = 0

    private fun selfTest(p: Pipeline, words: List<String>) {
        val out = JSONArray()
        for (f in frames()) {
            val bmp = BitmapFactory.decodeFile(f.path)
            val r = p.process(bmp)
            val dets = JSONArray()
            for (d in r.detections) dets.put(JSONArray(listOf(d.x0, d.y0, d.x1, d.y1, d.score, d.cls).map { it.toDouble() }))
            out.put(JSONObject().put("file", f.name).put("w", r.frameW).put("h", r.frameH).put("detections", dets)
                .put("outline_points", JSONArray(r.outlines.map { it.points.size / 2 })).put("ms", r.totalMs))
            overlay.show(r, bmp, hud(p, r, 0.0))
        }
        val dir = File(getExternalFilesDir(null), "bench").apply { mkdirs() }
        val res = JSONObject().put("words", JSONArray(words)).put("variant", variant)
            .put("active_backends", JSONObject(p.activeBackends())).put("frames", out)
        File(dir, "selftest.json").writeText(res.toString(1))
        Log.i(TAG, "SEEANYTHING_SELFTEST_DONE ${File(dir, "selftest.json").path}")
    }

    private fun startCamera() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.CAMERA), 1)
            return
        }
        val fut = ProcessCameraProvider.getInstance(this)
        fut.addListener({
            val provider = fut.get()
            val pv = Preview.Builder().build().also { it.surfaceProvider = preview.surfaceProvider }
            val sel = ResolutionSelector.Builder().setResolutionStrategy(
                ResolutionStrategy(Size(1280, 960), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER)).build()
            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(sel)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
            analysis.setAnalyzer(infer) { img -> analyze(img) }
            provider.unbindAll()
            provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, pv, analysis)
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analyze(img: ImageProxy) {
        val p = pipeline
        try {
            if (p == null || !running) return
            handleFrame(p, cameraBitmap(img), img.imageInfo.rotationDegrees, showFrame = false)
            bench?.let { checkBench(it, p) }
        } finally {
            img.close()
        }
    }

    private var camBmp: Bitmap? = null

    /**
     * The RGBA_8888 analysis frame copied into one reused bitmap (no allocation per frame). Rotation is left to
     * the pipeline, which rotates and scales into each model input in a single step.
     */
    private fun cameraBitmap(img: ImageProxy): Bitmap {
        val plane = img.planes[0]
        if (plane.pixelStride != 4 || plane.rowStride != img.width * 4) return img.toBitmap()
        var b = camBmp
        if (b == null || b.width != img.width || b.height != img.height) {
            b = Bitmap.createBitmap(img.width, img.height, Bitmap.Config.ARGB_8888)
            camBmp = b
        }
        val buf = plane.buffer
        buf.rewind()
        b.copyPixelsFromBuffer(buf)
        return b
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) startCamera()
        else fail("camera permission denied; use source=images")
    }

    private fun fail(msg: String, e: Throwable? = null) {
        Log.e(TAG, "SEEANYTHING_ERROR $msg", e)
        runOnUiThread { input.setText(msg) }
        bench?.let {
            it.errors.put(msg)
            it.write(JSONObject().put("fatal", msg))
        }
    }

    override fun onDestroy() {
        running = false
        infer.execute { pipeline?.close() }
        infer.shutdown()
        super.onDestroy()
    }

    companion object {
        const val TAG = "seeanything"
    }
}
