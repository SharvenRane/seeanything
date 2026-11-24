package io.github.sharvenrane.seeanything.bench

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.os.Debug
import android.os.PowerManager
import io.github.sharvenrane.seeanything.core.LatencyStats
import io.github.sharvenrane.seeanything.pipeline.FrameResult
import io.github.sharvenrane.seeanything.pipeline.batteryTempC
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/** Scripted run settings, read from intent extras (see docs/STATUS.md, phase 2 steps). */
data class BenchConfig(
    val enabled: Boolean,
    val durationS: Int,
    val switchEveryS: Int,
    val switchWords: List<String>,
    val warmupS: Int,
    val tag: String,
)

/**
 * Collects everything the phase 2 spike reports: per stage latency, fps per 10 s window, word
 * switch latency, memory (PSS) and thermal status over time. Writes one JSON file.
 */
class BenchRecorder(private val ctx: Context, val cfg: BenchConfig, private val stats: LatencyStats) {
    private val t0 = System.currentTimeMillis()
    private val windows = JSONArray()
    private var winStart = t0
    private var winFrames = 0
    private val memory = JSONArray()
    private val thermal = JSONArray()
    private val switches = JSONArray()
    private var lastSample = 0L
    private var peakPssMb = 0.0
    var frames = 0
        private set
    val errors = JSONArray()
    /** Camera frames delivered so far (all of them, converted or not) and the thermal mode, for the windows. */
    var cameraFrames: (() -> Int)? = null
    var modeName: (() -> String)? = null
    private var winCamera0 = 0

    fun elapsedS(): Double = (System.currentTimeMillis() - t0) / 1000.0

    fun onFrame(r: FrameResult) {
        frames++
        winFrames++
        val now = System.currentTimeMillis()
        if (now - winStart >= 10_000) {
            val cam = cameraFrames?.invoke() ?: 0
            // fps = inferred frames (the overlay is redrawn once per inferred frame), camera_fps = frames CameraX delivered
            windows.put(JSONObject().put("t_s", (now - t0) / 1000.0).put("fps", winFrames * 1000.0 / (now - winStart))
                .put("inferred_fps", winFrames * 1000.0 / (now - winStart))
                .put("camera_fps", (cam - winCamera0) * 1000.0 / (now - winStart))
                .put("thermal_mode", modeName?.invoke() ?: "off")
                .put("detections", r.detections.size))
            winCamera0 = cam
            winStart = now
            winFrames = 0
        }
        if (now - lastSample >= 5_000) {
            lastSample = now
            sampleSystem(now)
        }
    }

    fun onWordSwitch(words: List<String>, textMs: Double, firstFrameMs: Double) {
        switches.put(JSONObject().put("t_s", elapsedS()).put("words", JSONArray(words)).put("text_encode_ms", textMs)
            .put("switch_to_first_frame_ms", firstFrameMs))
    }

    private fun sampleSystem(now: Long) {
        val mi = Debug.MemoryInfo()
        Debug.getMemoryInfo(mi)
        val pss = mi.totalPss / 1024.0
        peakPssMb = maxOf(peakPssMb, pss)
        val nativeHeap = Debug.getNativeHeapAllocatedSize() / 1e6
        memory.put(JSONObject().put("t_s", (now - t0) / 1000.0).put("pss_mb", pss).put("native_heap_mb", nativeHeap))
        val pm = ctx.getSystemService(Context.POWER_SERVICE) as PowerManager
        thermal.put(JSONObject().put("t_s", (now - t0) / 1000.0).put("status", pm.currentThermalStatus)
            .put("headroom_10s", num(pm.getThermalHeadroom(10).toDouble()))
            .put("battery_c", num(batteryTempC(ctx).toDouble())))
    }

    fun write(extra: JSONObject): File {
        sampleSystem(System.currentTimeMillis())
        val st = JSONObject()
        for (k in stats.stages().sorted()) {
            val s = stats.summary(k) ?: continue
            st.put(k, JSONObject().put("n", s.n).put("mean_ms", s.mean).put("p50_ms", s.p50).put("p90_ms", s.p90)
                .put("p99_ms", s.p99).put("min_ms", s.min).put("max_ms", s.max))
        }
        val fps = (0 until windows.length()).map { windows.getJSONObject(it).getDouble("fps") }
        val am = ctx.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val out = JSONObject()
            .put("tag", cfg.tag)
            .put("device", JSONObject().put("manufacturer", Build.MANUFACTURER).put("model", Build.MODEL)
                .put("soc", Build.SOC_MODEL).put("sdk", Build.VERSION.SDK_INT).put("abi", Build.SUPPORTED_ABIS.firstOrNull())
                .put("is_emulator", Build.HARDWARE.contains("ranchu") || Build.FINGERPRINT.contains("generic"))
                .put("memory_class_mb", am.memoryClass))
            .put("duration_s", elapsedS())
            .put("frames", frames)
            .put("fps_mean", if (elapsedS() > 0) frames / elapsedS() else 0.0)
            .put("fps_windows", windows)
            .put("fps_first_minute", num(fps.take(6).averageOrNaN()))
            .put("fps_last_minute", num(fps.takeLast(6).averageOrNaN()))
            .put("stages", st)
            .put("word_switches", switches)
            .put("memory", memory)
            .put("peak_pss_mb", peakPssMb)
            .put("thermal", thermal)
            .put("errors", errors)
        for (k in extra.keys()) out.put(k, extra.get(k))
        val dir = File(ctx.getExternalFilesDir(null), "bench").apply { mkdirs() }
        val f = File(dir, "${cfg.tag}.json")
        f.writeText(out.toString(1))
        return f
    }

    private fun List<Double>.averageOrNaN() = if (isEmpty()) Double.NaN else average()

    // org.json rejects NaN and infinity
    private fun num(x: Double): Any = if (x.isNaN() || x.isInfinite()) JSONObject.NULL else x
}
