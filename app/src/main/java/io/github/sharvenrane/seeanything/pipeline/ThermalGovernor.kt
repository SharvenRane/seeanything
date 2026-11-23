package io.github.sharvenrane.seeanything.pipeline

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import io.github.sharvenrane.seeanything.core.ThermalPolicy
import io.github.sharvenrane.seeanything.runtime.NpuPerf
import org.json.JSONArray
import org.json.JSONObject

/** Battery temperature in degrees C from the sticky ACTION_BATTERY_CHANGED broadcast, NaN when unknown. */
fun batteryTempC(ctx: Context): Float {
    val i: Intent = ctx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED)) ?: return Float.NaN
    val t = i.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
    return if (t == Int.MIN_VALUE) Float.NaN else t / 10f
}

/**
 * Applies ThermalPolicy to a running pipeline (thermal_policy=adaptive; off keeps the requested NPU mode
 * and the full cadence and only records the readings).
 *
 *   BURST      the requested npu_perf (burst by default)
 *   SUSTAINED  NpuPerf.SUSTAINED (LiteRT HtpPerformanceMode.SUSTAINED_HIGH_PERFORMANCE)
 *   THROTTLED  SUSTAINED, plus detector on every 2nd frame (the caller skips frames while
 *              skipFrame() says so) and the mask encoder at twice the base interval
 *
 * Readings come from PowerManager (thermal status, getThermalHeadroom with a 10 s forecast) and the
 * battery temperature, every 2 s and right away when the thermal status listener fires. tick() runs on
 * the inference thread, after a frame, because a mode switch reloads the NPU graphs.
 */
class ThermalGovernor(
    private val ctx: Context,
    val adaptive: Boolean,
    private val basePerf: NpuPerf,
    private val baseMaskEvery: Int,
    private val policy: ThermalPolicy = ThermalPolicy(),
) {
    private val pm = ctx.getSystemService(PowerManager::class.java)
    private val t0 = SystemClock.elapsedRealtime()
    private var lastCheck = 0L
    @Volatile private var dirty = true
    @Volatile var throttled = false
        private set
    private var skipToggle = 0
    @Volatile var framesSkipped = 0
        private set
    private val events = JSONArray()
    private val listener = PowerManager.OnThermalStatusChangedListener { dirty = true }
    var lastSample: ThermalPolicy.Sample? = null
        private set

    val mode get() = policy.mode

    fun start() {
        try {
            pm.addThermalStatusListener(ctx.mainExecutor, listener)
        } catch (e: Throwable) {
            Log.w(TAG, "no thermal status listener: ${e.message}")
        }
    }

    fun stop() {
        try {
            pm.removeThermalStatusListener(listener)
        } catch (_: Throwable) {
        }
    }

    /** Camera thread: true for the frames to drop while THROTTLED (every other one). */
    fun skipFrame(): Boolean {
        if (!throttled) return false
        skipToggle = skipToggle xor 1
        if (skipToggle == 1) framesSkipped++
        return skipToggle == 1
    }

    /** Inference thread, after each frame. */
    fun tick(p: Pipeline) {
        val now = SystemClock.elapsedRealtime()
        if (!dirty && now - lastCheck < 2000) return
        dirty = false
        lastCheck = now
        val s = ThermalPolicy.Sample((now - t0) / 1000.0, pm.currentThermalStatus, pm.getThermalHeadroom(10), batteryTempC(ctx))
        lastSample = s
        if (!adaptive) return
        val from = policy.mode
        val to = policy.update(s) ?: return
        val perf = if (to == ThermalPolicy.Mode.BURST) basePerf else NpuPerf.SUSTAINED
        val switchMs = p.setNpuPerf(perf)
        throttled = to == ThermalPolicy.Mode.THROTTLED
        p.maskEvery = if (throttled) baseMaskEvery * 2 else baseMaskEvery
        val e = policy.events.last()
        Log.i(TAG, "thermal $from -> $to (${e.reason}): status ${s.status}, headroom ${s.headroom}, battery ${s.batteryC} C, " +
            "htp $perf, reload ${"%.0f".format(switchMs)} ms, mask_every ${p.maskEvery}")
        events.put(JSONObject().put("t_s", s.tS).put("from", from.name.lowercase()).put("to", to.name.lowercase())
            .put("reason", e.reason).put("status", s.status).put("headroom", num(s.headroom)).put("battery_c", num(s.batteryC))
            .put("npu_perf", perf.name.lowercase()).put("reload_ms", switchMs).put("mask_every", p.maskEvery))
    }

    /** Fields for the bench JSON. */
    fun toJson(p: Pipeline): JSONObject {
        val secs = JSONObject()
        if (adaptive) {
            policy.closeAt((SystemClock.elapsedRealtime() - t0) / 1000.0)
            for ((m, v) in policy.secondsInMode()) secs.put(m.name.lowercase(), v)
        }
        return JSONObject().put("thermal_policy", if (adaptive) "adaptive" else "off")
            .put("thermal_events", events).put("thermal_mode_seconds", secs)
            .put("thermal_mode_final", policy.mode.name.lowercase()).put("frames_skipped_thermal", framesSkipped)
            .put("npu_perf_final", p.npuPerf.name.lowercase())
    }

    private fun num(x: Float): Any = if (x.isNaN() || x.isInfinite()) JSONObject.NULL else x.toDouble()

    companion object {
        const val TAG = "seeanything"
    }
}
