package io.github.sharvenrane.seeanything

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.os.Bundle
import android.os.Process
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
import android.widget.SeekBar
import android.widget.TextView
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
import io.github.sharvenrane.seeanything.pipeline.Prepared
import io.github.sharvenrane.seeanything.pipeline.ThermalGovernor
import io.github.sharvenrane.seeanything.runtime.Backend
import io.github.sharvenrane.seeanything.runtime.NpuPerf
import io.github.sharvenrane.seeanything.ui.OverlayView
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

/**
 * Intent extras (all optional):
 *   backend      npu | gpu | cpu                 (default npu, falls back npu -> gpu -> cpu)
 *   npu_perf     sustained | burst | high | default   (HTP power mode, default sustained)
 *   thermal_policy adaptive | off                  (default adaptive: normal, throttled, cool, paused)
 *   variant      edgetam | fp16i8 | fp32 | fp16 | int8dyn | w8a16 | w8a8   (default by backend, see ModelStore)
 *   words        comma separated words            (default "cup")
 *   source       camera | images                  (images = loop over the jpg and png files in files/frames)
 *   masks        true | false                     (default true)
 *   min_score    float 0.05 to 0.60: lowest box score drawn (default 0.16, also a slider on screen)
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
    // two stage pipeline: the camera thread converts and packs frames, the inference thread only runs models
    private val infer: ExecutorService = Executors.newSingleThreadExecutor { r ->
        Thread({ Process.setThreadPriority(Process.THREAD_PRIORITY_DISPLAY); r.run() }, "seeanything-infer")
    }
    private val camera: ExecutorService = Executors.newSingleThreadExecutor { Thread(it, "seeanything-camera") }
    // three prepared slots: one in inference, one waiting (always the newest frame), one being packed
    private val freeSlots = ArrayBlockingQueue<Prepared>(3)
    private val pendingSlot = AtomicReference<Prepared?>(null)
    private val framesDropped = AtomicInteger(0)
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
    private val minScore by lazy { (args.getString("min_score")?.toFloatOrNull() ?: io.github.sharvenrane.seeanything.core.OwlPost.APP_THRESHOLD).coerceIn(0.05f, 0.60f) }
    private val thermalAdaptive by lazy { (args.getString("thermal_policy") ?: "adaptive").lowercase() != "off" }
    private var thermal: ThermalGovernor? = null
    // cool mode asks for a smaller analysis stream (less camera and conversion work); main thread only
    private var cameraLowRes = false
    private var slotsMade = false
    private val mainHandler by lazy { android.os.Handler(mainLooper) }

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
        // second row: the lowest score a box needs to be drawn (5 to 60 percent)
        val scoreLabel = TextView(this).apply { setTextColor(Color.WHITE); text = scoreText(minScore) }
        val scoreBar = SeekBar(this).apply {
            max = 55
            progress = Math.round(minScore * 100) - 5
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(s: SeekBar?, value: Int, fromUser: Boolean) {
                    val v = (value + 5) / 100f
                    scoreLabel.text = scoreText(v)
                    pipeline?.minScore = v
                }
                override fun onStartTrackingTouch(s: SeekBar?) {}
                override fun onStopTrackingTouch(s: SeekBar?) {}
            })
        }
        val row2 = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; setPadding(0, 4, 0, 0) }
        row2.addView(scoreLabel)
        row2.addView(scoreBar, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        val top = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(0x99000000.toInt())
        }
        bar.setBackgroundColor(0x00000000)
        top.addView(bar)
        top.addView(row2.also { it.setPadding(16, 0, 16, 8) })
        root.addView(top, FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP))
        top.addOnLayoutChangeListener { _, _, _, _, bottom, _, _, _, _ -> overlay.hudTop = bottom.toFloat() }
        setContentView(root)
    }

    private fun scoreText(v: Float) = "min score %.2f".format(v)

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
            fail("missing model files in ${store.dir}: $missing (get them with scripts/get_models.sh, then push them with spike/push_models.sh)")
            return
        }
        try {
            val dir = "tokenizer"
            val tok = ClipTokenizer.fromGzip(assets.open("$dir/vocab.json.gzip"), assets.open("$dir/merges.txt.gzip"))
            val p = Pipeline(this, store, backend, variant, npuPerf = npuPerf, tokenizer = tok, masksOn = args.getBoolean("masks", true), minScore = minScore,
                holdFrames = if (source == "camera" && !args.getBoolean("selftest", false)) 2 else 0,
                maxMasks = args.getInt("max_masks", 4), maskEvery = args.getInt("mask_every", 1))
            pipeline = p
            thermal = ThermalGovernor(this, thermalAdaptive, p.maskEvery,
                onCameraLowRes = { low -> if (source == "camera") runOnUiThread { cameraLowRes = low; startCamera() } },
                onPausedNote = { note -> overlay.note = note; overlay.postInvalidate() },
            ).also { it.start() }
            startPausedTicker(p)
            val textMs = p.setWords(words)
            Log.i(TAG, "pipeline ready: ${p.description}, active ${p.activeBackends()}, load ms ${p.loadMs()}, first words $textMs ms")
            if (args.getBoolean("bench", false)) {
                val sw = (args.getString("switch_words") ?: "cup|banana|scissors|keys,phone|book|dog")
                    .split('|').map { it.trim() }.filter { it.isNotEmpty() }
                bench = BenchRecorder(this, BenchConfig(true, args.getInt("duration_s", 60), args.getInt("switch_every_s", 15),
                    sw, args.getInt("warmup_s", 5), args.getString("tag") ?: "bench_${backend.name.lowercase()}_$variant"), p.stats).also { br ->
                    br.cameraFrames = { thermal?.cameraFrames?.get() ?: 0 }
                    br.modeName = { thermal?.mode?.name?.lowercase() ?: "off" }
                }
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
            val g = thermal
            val wait = g?.waitMs() ?: 0L
            if (wait > 0) {
                // capped or paused by the thermal policy: idle instead of running the next frame
                Thread.sleep(wait)
                if (g?.paused == true) g.tick(p)
            } else {
                g?.cameraFrames?.incrementAndGet()
                g?.converted?.incrementAndGet()
                val bmp = bitmaps[i % bitmaps.size]
                handleFrame(p, bmp) { p.process(bmp, 0) }
                i++
            }
            if (bench?.let { checkBench(it, p) } == true) break
        }
    }

    /** Runs one frame on the inference thread; shown is the bitmap to draw under the overlay (image mode only). */
    private fun handleFrame(p: Pipeline, shown: Bitmap?, compute: () -> FrameResult) {
        applyPendingWords(p)
        val r = try {
            compute()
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
        overlay.show(r, shown, hud(p, r, f))
        thermal?.tick(p)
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

    /**
     * While the thermal policy has paused inference no frames reach the inference thread, so this timer keeps
     * the readings (and the bench clock) going until the phone cools.
     */
    private fun startPausedTicker(p: Pipeline) {
        val tick = object : Runnable {
            override fun run() {
                if (!running) return
                if (source == "camera" && thermal?.paused == true) {
                    infer.execute {
                        thermal?.tick(p)
                        bench?.let { checkBench(it, p) }
                    }
                }
                mainHandler.postDelayed(this, 2000)
            }
        }
        mainHandler.postDelayed(tick, 2000)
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
            .put("input_paths", JSONObject(p.inputPaths())).put("decoder_batch", p.decoderBatch).put("mask_model", if (p.edgetam) "edgetam" else "mobilesam")
            .also { j -> thermal?.toJson(b.elapsedS(), b.frames)?.let { tj -> for (k in tj.keys()) j.put(k, tj.get(k)) } }
            .put("npu_perf_note", "fixed for the session; the thermal policy changes the work rate, not the HTP mode")
            .put("frames_dropped", framesDropped.get()).put("pipeline", if (source == "camera") "two_thread" else "one_thread")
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
                ResolutionStrategy(if (cameraLowRes) Size(640, 480) else Size(1280, 960), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER)).build()
            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(sel)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
            val p = pipeline ?: return@addListener
            if (!slotsMade) { repeat(3) { freeSlots.offer(p.newPrepared()) }; slotsMade = true }
            analysis.setAnalyzer(camera) { img -> analyze(p, img) }
            provider.unbindAll()
            provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, pv, analysis)
        }, ContextCompat.getMainExecutor(this))
    }

    /**
     * Camera thread: copy, rotate, scale and pack the newest frame into a free slot, then hand it to the
     * inference thread. A waiting slot that was not picked up yet is replaced by the newer one, so latency
     * never grows; with no free slot the frame is dropped.
     */
    private fun analyze(p: Pipeline, img: ImageProxy) {
        val slot = try {
            pack(p, img)
        } finally {
            img.close()
        } ?: return
        val older = pendingSlot.getAndSet(slot)
        if (older != null) {
            framesDropped.incrementAndGet()
            freeSlots.offer(older)
        } else {
            infer.execute { drain(p) }
        }
    }

    private fun pack(p: Pipeline, img: ImageProxy): Prepared? {
        if (!running) return null
        val g = thermal
        g?.cameraFrames?.incrementAndGet()
        // convert only frames that will be inferred: not while one is still waiting, not over the thermal cap
        if (pendingSlot.get() != null) {
            g?.skippedBusy?.incrementAndGet()
            return null
        }
        if (g != null && !g.admit()) return null
        val slot = freeSlots.poll()
        if (slot == null) {
            framesDropped.incrementAndGet()
            return null
        }
        return try {
            p.prepare(cameraBitmap(img), img.imageInfo.rotationDegrees, slot)
        } catch (e: Throwable) {
            freeSlots.offer(slot)
            Log.e(TAG, "prepare failed", e)
            null
        }
    }

    /** Inference thread: run the newest prepared frame until none is waiting. */
    private fun drain(p: Pipeline) {
        while (running) {
            val s = pendingSlot.getAndSet(null) ?: return
            try {
                handleFrame(p, null) { p.infer(s) }
            } finally {
                freeSlots.offer(s)
            }
            bench?.let { if (checkBench(it, p)) return }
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
        thermal?.stop()
        infer.execute { pipeline?.close() }
        infer.shutdown()
        camera.shutdown()
        super.onDestroy()
    }

    companion object {
        const val TAG = "seeanything"
    }
}
