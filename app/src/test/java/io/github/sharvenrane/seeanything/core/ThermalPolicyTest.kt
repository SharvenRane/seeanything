package io.github.sharvenrane.seeanything.core

import io.github.sharvenrane.seeanything.core.ThermalPolicy.Mode
import io.github.sharvenrane.seeanything.core.ThermalPolicy.Sample
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ThermalPolicyTest {
    private fun s(t: Double, status: Int = 0, headroom: Float = 0.3f, battery: Float = 33f) = Sample(t, status, headroom, battery)

    @Test
    fun staysInBurstWhileCool() {
        val p = ThermalPolicy()
        for (t in 0..100 step 2) assertNull(p.update(s(t.toDouble())))
        assertEquals(Mode.BURST, p.mode)
        assertEquals(0, p.events.size)
    }

    @Test
    fun moderateStatusHeadroomOrBatteryGoesSustained() {
        assertEquals(Mode.SUSTAINED, ThermalPolicy().update(s(0.0, status = 2)))
        assertEquals(Mode.SUSTAINED, ThermalPolicy().update(s(0.0, headroom = 0.8f)))
        assertEquals(Mode.SUSTAINED, ThermalPolicy().update(s(0.0, battery = 42.5f)))
    }

    @Test
    fun severeJumpsStraightToThrottled() {
        val p = ThermalPolicy()
        assertEquals(Mode.THROTTLED, p.update(s(0.0, status = 4)))
        assertEquals(Mode.BURST, p.events[0].from)
        assertEquals("status 4", p.events[0].reason)
        assertEquals(Mode.THROTTLED, ThermalPolicy().update(s(0.0, battery = 56f)))
    }

    @Test
    fun coolsDownOneLevelAtATimeAfterTheHoldTime() {
        val p = ThermalPolicy()
        p.update(s(0.0, status = 3))
        // cool enough to leave THROTTLED, but not for 30 s yet
        assertNull(p.update(s(2.0, status = 2, headroom = 0.7f, battery = 40f)))
        assertNull(p.update(s(31.0, status = 2, headroom = 0.7f, battery = 40f)))
        assertEquals(Mode.SUSTAINED, p.update(s(32.0, status = 2, headroom = 0.7f, battery = 40f)))
        // still moderate: no further step down, however long it lasts
        assertNull(p.update(s(100.0, status = 2, headroom = 0.7f, battery = 40f)))
        assertEquals(Mode.SUSTAINED, p.mode)
        // really cool now: BURST after another 30 s
        assertNull(p.update(s(101.0)))
        assertEquals(Mode.BURST, p.update(s(131.0)))
        assertEquals(listOf(Mode.THROTTLED, Mode.SUSTAINED, Mode.BURST), p.events.map { it.to })
    }

    @Test
    fun hysteresisDoesNotFlapAroundTheLine() {
        val p = ThermalPolicy()
        p.update(s(0.0, headroom = 0.76f))
        // headroom hovering between the cooling line (0.60) and the heating line (0.75): stays SUSTAINED
        for (k in 1..60) assertNull(p.update(s(k * 2.0, headroom = if (k % 2 == 0) 0.74f else 0.65f)))
        assertEquals(1, p.events.size)
    }

    @Test
    fun aWarmReadingRestartsTheCoolingClock() {
        val p = ThermalPolicy()
        p.update(s(0.0, status = 2))
        assertNull(p.update(s(1.0)))
        assertNull(p.update(s(20.0)))
        assertNull(p.update(s(21.0, battery = 40f))) // above the 39 C cooling line
        assertNull(p.update(s(22.0)))
        assertNull(p.update(s(51.0)))
        assertEquals(Mode.BURST, p.update(s(52.0)))
    }

    @Test
    fun unknownReadingsDoNotTrigger() {
        val p = ThermalPolicy()
        assertNull(p.update(s(0.0, headroom = Float.NaN, battery = Float.NaN)))
        p.update(s(1.0, status = 2))
        assertNull(p.update(s(2.0, headroom = Float.NaN, battery = Float.NaN)))
        assertEquals(Mode.BURST, p.update(s(32.0, headroom = Float.NaN, battery = Float.NaN)))
    }

    @Test
    fun countsSecondsPerMode() {
        val p = ThermalPolicy()
        p.update(s(0.0))
        p.update(s(10.0, status = 2))
        p.update(s(25.0, status = 2))
        val m = p.secondsInMode()
        assertEquals(10.0, m.getValue(Mode.BURST), 1e-9)
        assertEquals(15.0, m.getValue(Mode.SUSTAINED), 1e-9)
        assertEquals(0.0, m.getValue(Mode.THROTTLED), 1e-9)
        p.closeAt(30.0)
        assertEquals(20.0, p.secondsInMode().getValue(Mode.SUSTAINED), 1e-9)
        assertEquals(Mode.SUSTAINED, p.mode)
    }
}
