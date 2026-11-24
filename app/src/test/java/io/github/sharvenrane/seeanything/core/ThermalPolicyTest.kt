package io.github.sharvenrane.seeanything.core

import io.github.sharvenrane.seeanything.core.ThermalPolicy.Mode
import io.github.sharvenrane.seeanything.core.ThermalPolicy.Sample
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ThermalPolicyTest {
    private fun s(t: Double, status: Int = 0, headroom: Float = 0.3f, battery: Float = 33f) = Sample(t, status, headroom, battery)

    @Test
    fun staysNormalWhileCool() {
        val p = ThermalPolicy()
        for (t in 0..100 step 2) assertNull(p.update(s(t.toDouble())))
        assertEquals(Mode.NORMAL, p.mode)
        assertEquals(0, p.events.size)
    }

    @Test
    fun anInstantHeadroomSpikeAloneDoesNothing() {
        // the 2026-11-23 soak: headroom 0.75 after 5 s from NPU load alone, battery 35.9 C
        val p = ThermalPolicy()
        assertNull(p.update(s(0.0, headroom = 0.3f)))
        assertNull(p.update(s(2.0, headroom = 0.99f)))
        assertNull(p.update(s(4.9, headroom = 0.75f, battery = 35.9f)))
        assertEquals(Mode.NORMAL, p.mode)
    }

    @Test
    fun aSustainedHighHeadroomAverageThrottles() {
        val p = ThermalPolicy()
        var t = 0.0
        while (t <= 40.0) {
            p.update(s(t, headroom = 0.97f))
            t += 2.0
        }
        assertEquals(Mode.THROTTLED, p.mode)
        assertTrue(p.events[0].reason.startsWith("headroom 30 s avg"))
    }

    @Test
    fun statusAndBatteryPickTheLevel() {
        assertEquals(Mode.THROTTLED, ThermalPolicy().update(s(0.0, status = 2)))
        assertEquals(Mode.THROTTLED, ThermalPolicy().update(s(0.0, battery = 42.5f)))
        assertEquals(Mode.COOL, ThermalPolicy().update(s(0.0, status = 3)))
        assertEquals(Mode.COOL, ThermalPolicy().update(s(0.0, battery = 45f)))
        assertEquals(Mode.PAUSED, ThermalPolicy().update(s(0.0, status = 5)))
        assertEquals(Mode.PAUSED, ThermalPolicy().update(s(0.0, battery = 51.7f)))
        val p = ThermalPolicy()
        p.update(s(0.0, status = 4))
        assertEquals(Mode.COOL, p.mode)
        assertEquals("status 4", p.events[0].reason)
    }

    @Test
    fun limitsTightenWithEachLevel() {
        val c = ThermalPolicy.Config()
        assertEquals(0.0, c.limits.getValue(Mode.NORMAL).maxFps, 0.0)
        assertEquals(10.0, c.limits.getValue(Mode.THROTTLED).maxFps, 0.0)
        assertEquals(7.0, c.limits.getValue(Mode.COOL).maxFps, 0.0)
        assertEquals(2000L, c.limits.getValue(Mode.COOL).maskIntervalMs)
        assertTrue(c.limits.getValue(Mode.COOL).lowResCamera)
        assertTrue(c.limits.getValue(Mode.PAUSED).paused)
    }

    @Test
    fun coolsDownOneLevelAtATimeAfterTheHoldTime() {
        val p = ThermalPolicy()
        p.update(s(0.0, battery = 50.5f))
        assertEquals(Mode.PAUSED, p.mode)
        // under 47 C and status 3 or less: leaves PAUSED after 30 s, for COOL only
        assertNull(p.update(s(2.0, status = 3, battery = 46f)))
        assertNull(p.update(s(31.0, status = 3, battery = 46f)))
        assertEquals(Mode.COOL, p.update(s(32.0, status = 3, battery = 46f)))
        // still 46 C: stays COOL however long
        assertNull(p.update(s(100.0, status = 2, battery = 46f)))
        assertNull(p.update(s(101.0, status = 2, battery = 42f)))
        assertEquals(Mode.THROTTLED, p.update(s(131.0, status = 2, battery = 42f)))
        assertNull(p.update(s(132.0, battery = 39f)))
        assertEquals(Mode.NORMAL, p.update(s(162.0, battery = 39f)))
        assertEquals(listOf(Mode.PAUSED, Mode.COOL, Mode.THROTTLED, Mode.NORMAL), p.events.map { it.to })
    }

    @Test
    fun hysteresisDoesNotFlapAroundTheLine() {
        val p = ThermalPolicy()
        p.update(s(0.0, battery = 42.1f))
        // battery hovering between the cooling line (40) and the heating line (42): stays THROTTLED
        for (k in 1..60) assertNull(p.update(s(k * 2.0, battery = if (k % 2 == 0) 41.9f else 40.5f)))
        assertEquals(1, p.events.size)
    }

    @Test
    fun aWarmReadingRestartsTheCoolingClock() {
        val p = ThermalPolicy()
        p.update(s(0.0, status = 2))
        assertNull(p.update(s(1.0)))
        assertNull(p.update(s(20.0)))
        assertNull(p.update(s(21.0, battery = 40.5f))) // above the 40 C cooling line
        assertNull(p.update(s(22.0)))
        assertNull(p.update(s(51.0)))
        assertEquals(Mode.NORMAL, p.update(s(52.0)))
    }

    @Test
    fun unknownReadingsDoNotTrigger() {
        val p = ThermalPolicy()
        assertNull(p.update(s(0.0, headroom = Float.NaN, battery = Float.NaN)))
        p.update(s(1.0, status = 2))
        assertNull(p.update(s(2.0, headroom = Float.NaN, battery = Float.NaN)))
        // unknown headroom and battery count as cool
        assertEquals(Mode.NORMAL, p.update(s(32.0, headroom = Float.NaN, battery = Float.NaN)))
    }

    @Test
    fun countsSecondsPerMode() {
        val p = ThermalPolicy()
        p.update(s(0.0))
        p.update(s(10.0, status = 2))
        p.update(s(25.0, status = 2))
        val m = p.secondsInMode()
        assertEquals(10.0, m.getValue(Mode.NORMAL), 1e-9)
        assertEquals(15.0, m.getValue(Mode.THROTTLED), 1e-9)
        assertEquals(0.0, m.getValue(Mode.COOL), 1e-9)
        p.closeAt(30.0)
        assertEquals(20.0, p.secondsInMode().getValue(Mode.THROTTLED), 1e-9)
        assertEquals(Mode.THROTTLED, p.mode)
    }
}
