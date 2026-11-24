package io.github.sharvenrane.seeanything.pipeline

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Debug
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import io.github.sharvenrane.seeanything.core.ThermalPolicy
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.atomic.AtomicInteger

/** Battery temperature in degrees C from the sticky ACTION_BATTERY_CHANGED broadcast, NaN when unknown. */
fun batteryTempC(ctx: Context): Float {
    val i: Intent = ctx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED)) ?: return Float.NaN
    val t = i.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
    return if (t == Int.MIN_VALUE) Float.NaN else t / 10f
}

/**
 * Applies ThermalPolicy to a running pipeline (thermal_policy=adaptive; off keeps the full work rate and
 * only records the readings). The NPU mode is never changed (see ThermalPolicy); the levels limit work:
 * a cap on inferred frames per second that is enforced before the camera frame is converted, so skipped
 * frames cost no conversion, the mask cadence, the camera analysis resolution, and a full pause.
 *
 * Readings: PowerManager thermal status, getThermalHeadroom(10) (used as a 30 s average) and the battery
 * temperature, every 2 s and at once when the thermal status listener fires. tick() runs on the inference
 * thread after each frame; while paused there are no frames, so a timer on the main thread ticks instead.
 */
class ThermalGovernor(
    private val ctx: Context,
    val adaptive: Boolean,
    private val baseMaskEvery: Int,
    private val onCameraLowRes: (Boolean) -> Unit,
    private val onPausedNote: (String?) -> Unit,
    private val policy: ThermalPolicy = ThermalPolicy(),
) {
    private val pm = ctx.getSystemService(PowerManager::class.java)
    private val t0 = SystemClock.elapsedRealtime()
    private var lastCheck = 0L
    @Volatile private var dirty = true
    @Volatile private var minIntervalMs = 0L
    @Volatile var paused = false
        private set
    @Volatile private var lastAcceptedMs = 0L
    private val events = JSONArray()
    private val listener = PowerManager.OnThermalStatusChangedListener { dirty = true }
    private var lowRes = false

    // honest frame accounting for the bench JSON
    val cameraFrames = AtomicInteger()
    val converted = AtomicInteger()
    val skippedCap = AtomicInteger()
    val skippedPaused = AtomicInteger()
    // frames not converted because a converted frame is still waiting for the inference thread
    val skippedBusy = AtomicInteger()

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

    /** Camera thread, before any conversion: whether this frame should be converted and inferred. */
    fun admit(): Boolean {
        if (paused) {
            skippedPaused.incrementAndGet()
            return false
        }
        val now = SystemClock.elapsedRealtime()
        val gap = minIntervalMs
        if (gap > 0 && now - lastAcceptedMs < gap) {
            skippedCap.incrementAndGet()
            return false
        }
        lastAcceptedMs = now
        converted.incrementAndGet()
        return true
    }

    /** Image loop: ms to wait before the next frame (cap or pause), 0 to go on. */
    fun waitMs(): Long {
        if (paused) return 500
        val gap = minIntervalMs
        if (gap <= 0) return 0
        val left = gap - (SystemClock.elapsedRealtime() - lastAcceptedMs)
        if (left > 0) return left
        lastAcceptedMs = SystemClock.elapsedRealtime()
        return 0
    }

    /** Inference thread after each frame, or the main thread timer while paused. Synchronized for both. */
    @Synchronized
    fun tick(p: Pipeline) {
        val now = SystemClock.elapsedRealtime()
        if (!dirty && now - lastCheck < 2000) return
        dirty = false
        lastCheck = now
        val s = ThermalPolicy.Sample((now - t0) / 1000.0, pm.currentThermalStatus, pm.getThermalHeadroom(10), batteryTempC(ctx))
        if (!adaptive) return
        val from = policy.mode
        val to = policy.update(s) ?: return
        val lim = policy.limits
        minIntervalMs = if (lim.maxFps > 0) (1000.0 / lim.maxFps).toLong() else 0L
        p.maskEvery = baseMaskEvery * lim.maskEveryFactor
        p.maskIntervalMs = lim.maskIntervalMs
        paused = lim.paused
        if (lim.lowResCamera != lowRes) {
            lowRes = lim.lowResCamera
            onCameraLowRes(lowRes)
        }
        onPausedNote(if (paused) "Paused to cool down (battery ${"%.0f".format(s.batteryC)} C, thermal status ${s.status})" else null)
        val e = policy.events.last()
        val mi = Debug.MemoryInfo().also { Debug.getMemoryInfo(it) }
        val pss = mi.totalPss / 1024.0
        Log.i(TAG, "thermal $from -> $to (${e.reason}): status ${s.status}, headroom ${s.headroom}, 30 s avg ${e.headroomAvg}, " +
            "battery ${s.batteryC} C, max fps ${lim.maxFps}, mask_every ${p.maskEvery}, mask_interval_ms ${lim.maskIntervalMs}, " +
            "low res ${lim.lowResCamera}, paused $paused, pss ${"%.0f".format(pss)} MB")
        events.put(JSONObject().put("t_s", s.tS).put("from", from.name.lowercase()).put("to", to.name.lowercase())
            .put("reason", e.reason).put("status", s.status).put("headroom", num(s.headroom)).put("headroom_avg_30s", num(e.headroomAvg))
            .put("battery_c", num(s.batteryC)).put("max_fps", lim.maxFps).put("mask_every", p.maskEvery)
            .put("mask_interval_ms", lim.maskIntervalMs).put("low_res_camera", lim.lowResCamera).put("paused", paused)
            .put("pss_mb", pss))
    }

    /** Fields for the bench JSON. */
    @Synchronized
    fun toJson(durationS: Double, inferredFrames: Int): JSONObject {
        val secs = JSONObject()
        if (adaptive) {
            policy.closeAt((SystemClock.elapsedRealtime() - t0) / 1000.0)
            for ((m, v) in policy.secondsInMode()) secs.put(m.name.lowercase(), v)
        }
        val d = if (durationS > 0) durationS else Double.NaN
        return JSONObject().put("thermal_policy", if (adaptive) "adaptive" else "off")
            .put("thermal_events", events).put("thermal_mode_seconds", secs)
            .put("thermal_mode_final", policy.mode.name.lowercase())
            .put("camera_frames", cameraFrames.get()).put("converted_frames", converted.get())
            .put("skipped_thermal_cap", skippedCap.get()).put("skipped_thermal_paused", skippedPaused.get()).put("skipped_busy", skippedBusy.get())
            .put("camera_fps_mean", num((cameraFrames.get() / d).toFloat()))
            .put("inferred_fps_mean", num((inferredFrames / d).toFloat()))
            // the overlay is redrawn once per inferred frame, so displayed results per second equal inferred fps
            .put("displayed_fps_mean", num((inferredFrames / d).toFloat()))
    }

    private fun num(x: Float): Any = if (x.isNaN() || x.isInfinite()) JSONObject.NULL else x.toDouble()

    companion object {
        const val TAG = "seeanything"
    }
}
