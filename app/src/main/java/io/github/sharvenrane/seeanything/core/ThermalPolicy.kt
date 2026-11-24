package io.github.sharvenrane.seeanything.core

/**
 * Thermal policy for long camera sessions (pure state machine, no Android calls, so it is unit tested).
 * The NPU performance mode never changes inside a session: on the S24+ a CompiledModel created with a
 * different HTP mode was compiled again (23 s for the four graphs, native heap up by about 700 MB), so
 * the levels only change how much work runs:
 *
 *   NORMAL     every frame the pipeline can take, masks at the requested interval
 *   THROTTLED  at most 10 inferred frames per second, the mask encoder half as often
 *   COOL       at most 7 inferred frames per second, masks only after a word change or every 2 s,
 *              lower camera analysis resolution
 *   PAUSED     no inference at all, an on screen note, until the phone cools
 *
 * Inputs per sample: Android thermal status (PowerManager.THERMAL_STATUS_*: 0 none, 1 light, 2 moderate,
 * 3 severe, 4 critical, 5 emergency, 6 shutdown), thermal headroom (getThermalHeadroom; NaN when unknown)
 * and battery temperature in degrees C (NaN when unknown). Status and battery lead. The headroom is only
 * used as a 30 s average, because NPU load alone took the instant headroom to 0.75 within 5 s while the
 * battery sat at 35.9 C (soak of 2026-11-23).
 *
 * Going up is immediate and may skip levels. Going down is one level at a time, after the readings stay
 * below the cooling line of the current level for holdS seconds, so it does not flap.
 */
class ThermalPolicy(val cfg: Config = Config()) {
    enum class Mode { NORMAL, THROTTLED, COOL, PAUSED }

    /** Work limits per mode. maskIntervalMs > 0 means masks by time (and after a word change), not by frame count. */
    data class Limits(val maxFps: Double, val maskEveryFactor: Int, val maskIntervalMs: Long, val lowResCamera: Boolean, val paused: Boolean)

    data class Config(
        // entering a level: any of status, battery, 30 s headroom average
        val throttledStatus: Int = 2, val throttledBatteryC: Float = 42f, val throttledHeadroomAvg: Float = 0.95f,
        val coolStatus: Int = 3, val coolBatteryC: Float = 45f,
        val pauseStatus: Int = 5, val pauseBatteryC: Float = 50f,
        // leaving a level for the one below: all of these for holdS seconds
        val normalMaxStatus: Int = 1, val normalBelowBatteryC: Float = 40f, val normalBelowHeadroomAvg: Float = 0.85f,
        val throttledMaxStatus: Int = 2, val throttledBelowBatteryC: Float = 43f,
        val coolMaxStatus: Int = 3, val coolBelowBatteryC: Float = 47f,
        val holdS: Double = 30.0,
        val headroomWindowS: Double = 30.0,
        val limits: Map<Mode, Limits> = mapOf(
            Mode.NORMAL to Limits(0.0, 1, 0, false, false),
            Mode.THROTTLED to Limits(10.0, 2, 0, false, false),
            Mode.COOL to Limits(7.0, 1, 2000, true, false),
            Mode.PAUSED to Limits(0.0, 1, 0, true, true),
        ),
    )

    data class Sample(val tS: Double, val status: Int, val headroom: Float, val batteryC: Float)

    data class Event(val tS: Double, val from: Mode, val to: Mode, val reason: String, val sample: Sample, val headroomAvg: Float)

    var mode = Mode.NORMAL
        private set
    val events = ArrayList<Event>()
    private val secondsIn = HashMap<Mode, Double>()
    private var lastT = Double.NaN
    private var coolSince = Double.NaN
    private val window = ArrayDeque<Pair<Double, Float>>()

    val limits: Limits get() = cfg.limits.getValue(mode)

    /** Seconds spent in each mode so far (up to the last sample or closeAt). */
    fun secondsInMode(): Map<Mode, Double> = Mode.values().associateWith { secondsIn[it] ?: 0.0 }

    /** Counts time in the current mode up to tS without a reading (end of a run). */
    fun closeAt(tS: Double) {
        if (!lastT.isNaN() && tS > lastT) secondsIn[mode] = (secondsIn[mode] ?: 0.0) + (tS - lastT)
        lastT = tS
    }

    /** Mean of the non NaN headroom readings of the last headroomWindowS seconds, NaN when there are none. */
    fun headroomAvg(): Float {
        var sum = 0.0
        var n = 0
        for ((_, h) in window) if (!h.isNaN()) { sum += h; n++ }
        return if (n == 0) Float.NaN else (sum / n).toFloat()
    }

    /** Feeds one reading; returns the new mode when it changed, else null. */
    fun update(s: Sample): Mode? {
        closeAt(s.tS)
        window.addLast(Pair(s.tS, s.headroom))
        while (window.isNotEmpty() && s.tS - window.first().first > cfg.headroomWindowS) window.removeFirst()
        val avg = headroomAvg()
        val hot = demanded(s, avg)
        if (hot.ordinal > mode.ordinal) {
            coolSince = Double.NaN
            return switch(s, hot, reasonUp(s, avg, hot), avg)
        }
        if (mode == Mode.NORMAL) return null
        if (!cooledBelow(mode, s, avg)) {
            coolSince = Double.NaN
            return null
        }
        if (coolSince.isNaN()) coolSince = s.tS
        if (s.tS - coolSince < cfg.holdS) return null
        coolSince = Double.NaN
        return switch(s, Mode.values()[mode.ordinal - 1], "cool for ${cfg.holdS.toInt()} s", avg)
    }

    private fun switch(s: Sample, to: Mode, reason: String, avg: Float): Mode {
        events.add(Event(s.tS, mode, to, reason, s, avg))
        mode = to
        return to
    }

    private fun ge(x: Float, line: Float) = !x.isNaN() && x >= line
    private fun lt(x: Float, line: Float) = x.isNaN() || x < line

    /** The hottest mode the reading asks for. */
    fun demanded(s: Sample, avg: Float = headroomAvg()): Mode = when {
        s.status >= cfg.pauseStatus || ge(s.batteryC, cfg.pauseBatteryC) -> Mode.PAUSED
        s.status >= cfg.coolStatus || ge(s.batteryC, cfg.coolBatteryC) -> Mode.COOL
        s.status >= cfg.throttledStatus || ge(s.batteryC, cfg.throttledBatteryC) || ge(avg, cfg.throttledHeadroomAvg) -> Mode.THROTTLED
        else -> Mode.NORMAL
    }

    private fun cooledBelow(m: Mode, s: Sample, avg: Float): Boolean = when (m) {
        Mode.PAUSED -> s.status <= cfg.coolMaxStatus && lt(s.batteryC, cfg.coolBelowBatteryC)
        Mode.COOL -> s.status <= cfg.throttledMaxStatus && lt(s.batteryC, cfg.throttledBelowBatteryC)
        Mode.THROTTLED -> s.status <= cfg.normalMaxStatus && lt(s.batteryC, cfg.normalBelowBatteryC) &&
            lt(avg, cfg.normalBelowHeadroomAvg)
        Mode.NORMAL -> false
    }

    private fun reasonUp(s: Sample, avg: Float, to: Mode): String {
        val why = ArrayList<String>()
        val (st, bt) = when (to) {
            Mode.PAUSED -> Pair(cfg.pauseStatus, cfg.pauseBatteryC)
            Mode.COOL -> Pair(cfg.coolStatus, cfg.coolBatteryC)
            else -> Pair(cfg.throttledStatus, cfg.throttledBatteryC)
        }
        if (s.status >= st) why.add("status ${s.status}")
        if (ge(s.batteryC, bt)) why.add("battery ${"%.1f".format(s.batteryC)} C")
        if (to == Mode.THROTTLED && ge(avg, cfg.throttledHeadroomAvg)) why.add("headroom 30 s avg ${"%.2f".format(avg)}")
        return why.joinToString(", ")
    }
}
