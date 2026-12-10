package io.github.sharvenrane.seeanything.core

import org.junit.Assert.assertEquals
import org.junit.Test

class BoxHoldTest {
    private fun box(x: Float, cls: Int = 0) = Detection(x, 0f, x + 10f, 10f, 0.5f, cls)

    @Test
    fun holdsALostBoxForTwoFramesThenDropsIt() {
        val h = BoxHold(maxAge = 2)
        assertEquals(1, h.update(listOf(box(0f)), 0).size)
        assertEquals(1, h.update(emptyList(), 0).size)
        assertEquals(1, h.update(emptyList(), 0).size)
        assertEquals(0, h.update(emptyList(), 0).size)
    }

    @Test
    fun doesNotDoubleABoxThatIsStillThere() {
        val h = BoxHold()
        h.update(listOf(box(0f)), 0)
        assertEquals(1, h.update(listOf(box(1f)), 0).size)
    }

    @Test
    fun keepsAHeldBoxWhenANewBoxIsElsewhereOrAnotherWord() {
        val h = BoxHold()
        h.update(listOf(box(0f)), 0)
        assertEquals(2, h.update(listOf(box(100f)), 0).size)
        h.clear()
        h.update(listOf(box(0f, cls = 0)), 0)
        assertEquals(2, h.update(listOf(box(0f, cls = 1)), 0).size)
    }

    @Test
    fun newWordsClearHeldBoxes() {
        val h = BoxHold()
        h.update(listOf(box(0f)), 0)
        assertEquals(0, h.update(emptyList(), 1).size)
    }

    @Test
    fun zeroAgeTurnsHoldingOff() {
        val h = BoxHold(maxAge = 0)
        h.update(listOf(box(0f)), 0)
        assertEquals(0, h.update(emptyList(), 0).size)
    }
}
