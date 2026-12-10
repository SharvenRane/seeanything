package io.github.sharvenrane.seeanything.ui

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.view.View
import io.github.sharvenrane.seeanything.pipeline.FrameResult

/**
 * Draws outlines, boxes, labels and the HUD on top of the camera preview. In image source mode it
 * also draws the frame itself (fit centre); with the camera it maps frame pixels the way
 * PreviewView's default FILL_CENTER does.
 */
class OverlayView(ctx: Context) : View(ctx) {
    @Volatile var result: FrameResult? = null
    @Volatile var frame: Bitmap? = null
    @Volatile var fillCenter = true
    @Volatile var hud: List<String> = emptyList()
    // top of the stats block: just under the word box and the score slider, set by the activity after layout
    @Volatile var hudTop: Float = 200f
    /** Shown big in the middle while inference is paused (thermal policy); null hides it. */
    @Volatile var note: String? = null
    private val notePaint = Paint().apply { color = Color.WHITE; textSize = 44f; isAntiAlias = true; textAlign = Paint.Align.CENTER; setShadowLayer(6f, 0f, 0f, Color.BLACK) }

    private val palette = intArrayOf(0xFF00E5FF.toInt(), 0xFFFFD600.toInt(), 0xFFFF4081.toInt(), 0xFF76FF03.toInt(),
        0xFFFF9100.toInt(), 0xFFB388FF.toInt())
    private val box = Paint().apply { style = Paint.Style.STROKE; strokeWidth = 3f; isAntiAlias = true }
    private val dot = Paint().apply { style = Paint.Style.FILL }
    private val label = Paint().apply { color = Color.WHITE; textSize = 34f; isAntiAlias = true; setShadowLayer(4f, 0f, 0f, Color.BLACK) }
    private val hudPaint = Paint().apply { color = Color.WHITE; textSize = 30f; isAntiAlias = true; setShadowLayer(4f, 0f, 0f, Color.BLACK) }
    private val dst = RectF()
    private val hudBack = Paint().apply { color = 0x88000000.toInt(); style = Paint.Style.FILL }

    fun show(r: FrameResult, f: Bitmap?, hudLines: List<String>) {
        result = r
        frame = f
        hud = hudLines
        postInvalidate()
    }

    override fun onDraw(c: Canvas) {
        super.onDraw(c)
        val r = result
        if (r != null) {
            val fw = r.frameW.toFloat()
            val fh = r.frameH.toFloat()
            val s = if (fillCenter) maxOf(width / fw, height / fh) else minOf(width / fw, height / fh)
            val ox = (width - fw * s) / 2f
            val oy = (height - fh * s) / 2f
            frame?.let {
                dst.set(ox, oy, ox + fw * s, oy + fh * s)
                c.drawBitmap(it, null, dst, null)
            }
            val cell = maxOf(2f, 4f * s * fw / 1024f)
            for (o in r.outlines) {
                dot.color = palette[o.det.cls % palette.size]
                val p = o.points
                var i = 0
                while (i + 1 < p.size) {
                    val x = ox + p[i] * s
                    val y = oy + p[i + 1] * s
                    c.drawRect(x - cell / 2, y - cell / 2, x + cell / 2, y + cell / 2, dot)
                    i += 2
                }
            }
            for (d in r.detections) {
                box.color = palette[d.cls % palette.size]
                c.drawRect(ox + d.x0 * s, oy + d.y0 * s, ox + d.x1 * s, oy + d.y1 * s, box)
                val name = r.words.getOrNull(d.cls) ?: "?"
                c.drawText("$name ${"%.2f".format(d.score)}", ox + d.x0 * s + 6f, oy + d.y0 * s + 36f, label)
            }
        }
        if (hud.isNotEmpty()) c.drawRect(0f, hudTop, width.toFloat(), hudTop + 36f * hud.size + 14f, hudBack)
        var y = hudTop + 30f
        for (line in hud) {
            c.drawText(line, 24f, y, hudPaint)
            y += 36f
        }
        note?.let {
            c.drawRect(0f, height / 2f - 60f, width.toFloat(), height / 2f + 30f, hudBack)
            c.drawText(it, width / 2f, height / 2f, notePaint)
        }
    }
}
