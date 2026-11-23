package io.github.sharvenrane.seeanything.core

/**
 * Thermal policy for long camera sessions (pure state machine, no Android calls, so it is unit tested).
 *
 *   BURST      the configured NPU mode (burst by default), full detector and mask cadence
 *   SUSTAINED  HTP sustained high performance, same cadence
 *   THROTTLED  sustained, plus the detector on every 2nd frame and the mask encoder half as often
 *
 * Inputs per sample: Android thermal status (PowerManager.THERMAL_STATUS_*: 0 none, 1 light, 2 moderate,
 * 3 severe, 4 critical, 5 emergency, 6 shutdown), thermal headroom (getThermalHeadroom: 1.0 means the
 * device reaches severe throttling; NaN when unsupported or polled too often) and battery temperature in
 * degrees C (NaN when unknown). A burst soak on the S24+ took the battery to 56 C while charging and the
 * status to 4 or 5 (2026-11-23), so the battery is a trigger of its own.
 *
 * Going up is immediate and may skip a level. Going down is one level at a time and only after the
 * readings stay below the lower (cooling) thresholds for holdS seconds, so the mode does not flap.
 */
class ThermalPolicy(val cfg: Config = Config()) {
    enum class Mode { BURST, SUSTAINED, THROTTLED }

    data class Config(
        val sustainedHeadroom: Float = 0.75f,
        val throttledHeadroom: Float = 0.95f,
        val sustainedStatus: Int = 2, // MODERATE
        val throttledStatus: Int = 3, // SEVERE
        val sustainedBatteryC: Float = 42f,
        val throttledBatteryC: Float = 45f,
        // cooling thresholds (all must hold for holdS seconds to step down one level)
        val burstBelowHeadroom: Float = 0.60f,
        val burstMaxStatus: Int = 1, // LIGHT
        val burstBelowBatteryC: Float = 39f,
        val sustainedBelowHeadroom: Float = 0.85f,
        val sustainedMaxStatus: Int = 2, // MODERATE
        val sustainedBelowBatteryC: Float = 42f,
        val holdS: Double = 30.0,
    )

    data class Sample(val tS: Double, val status: Int, val headroom: Float, val batteryC: Float)

    data class Event(val tS: Double, val from: Mode, val to: Mode, val reason: String, val sample: Sample)

    var mode = Mode.BURST
        private set
    val events = ArrayList<Event>()
    private val secondsIn = HashMap<Mode, Double>()
    private var lastT = Double.NaN
    private var coolSince = Double.NaN

    /** Seconds spent in each mode so far (up to the last sample). */
    fun secondsInMode(): Map<Mode, Double> = Mode.values().associateWith { secondsIn[it] ?: 0.0 }

    /** Counts time in the current mode up to tS without a reading (end of a run). */
    fun closeAt(tS: Double) {
        if (!lastT.isNaN() && tS > lastT) secondsIn[mode] = (secondsIn[mode] ?: 0.0) + (tS - lastT)
        lastT = tS
    }

    /** Feeds one reading; returns the new mode when it changed, else null. */
    fun update(s: Sample): Mode? {
        if (!lastT.isNaN() && s.tS > lastT) secondsIn[mode] = (secondsIn[mode] ?: 0.0) + (s.tS - lastT)
        lastT = s.tS
        val hot = demanded(s)
        if (hot.ordinal > mode.ordinal) {
            coolSince = Double.NaN
            return switch(s, hot, reasonUp(s, hot))
        }
        if (mode == Mode.BURST) return null
        if (!cooledBelow(mode, s)) {
            coolSince = Double.NaN
            return null
        }
        if (coolSince.isNaN()) coolSince = s.tS
        if (s.tS - coolSince < cfg.holdS) return null
        coolSince = Double.NaN
        val down = Mode.values()[mode.ordinal - 1]
        return switch(s, down, "cool for ${cfg.holdS.toInt()} s")
    }

    private fun switch(s: Sample, to: Mode, reason: String): Mode {
        events.add(Event(s.tS, mode, to, reason, s))
        mode = to
        return to
    }

    private fun ge(x: Float, line: Float) = !x.isNaN() && x >= line
    private fun lt(x: Float, line: Float) = x.isNaN() || x < line

    /** The hottest mode the current reading asks for. */
    fun demanded(s: Sample): Mode = when {
        s.status >= cfg.throttledStatus || ge(s.headroom, cfg.throttledHeadroom) || ge(s.batteryC, cfg.throttledBatteryC) -> Mode.THROTTLED
        s.status >= cfg.sustainedStatus || ge(s.headroom, cfg.sustainedHeadroom) || ge(s.batteryC, cfg.sustainedBatteryC) -> Mode.SUSTAINED
        else -> Mode.BURST
    }

    /** Whether the reading is cool enough to leave mode m for the level below it. */
    private fun cooledBelow(m: Mode, s: Sample): Boolean = when (m) {
        Mode.THROTTLED -> s.status <= cfg.sustainedMaxStatus && lt(s.headroom, cfg.sustainedBelowHeadroom) &&
            lt(s.batteryC, cfg.sustainedBelowBatteryC)
        Mode.SUSTAINED -> s.status <= cfg.burstMaxStatus && lt(s.headroom, cfg.burstBelowHeadroom) &&
            lt(s.batteryC, cfg.burstBelowBatteryC)
        Mode.BURST -> false
    }

    private fun reasonUp(s: Sample, to: Mode): String {
        val st = if (to == Mode.THROTTLED) cfg.throttledStatus else cfg.sustainedStatus
        val hr = if (to == Mode.THROTTLED) cfg.throttledHeadroom else cfg.sustainedHeadroom
        val bt = if (to == Mode.THROTTLED) cfg.throttledBatteryC else cfg.sustainedBatteryC
        val why = ArrayList<String>()
        if (s.status >= st) why.add("status ${s.status}")
        if (ge(s.headroom, hr)) why.add("headroom ${"%.2f".format(s.headroom)}")
        if (ge(s.batteryC, bt)) why.add("battery ${"%.1f".format(s.batteryC)} C")
        return why.joinToString(", ")
    }
}
