package io.github.sharvenrane.seeanything.pipeline

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF

/**
 * One bitmap step per model input: the camera frame is rotated upright and scaled (or squashed) straight
 * into a reused target bitmap with one matrix, then read into a reused pixel array. Replaces the old
 * rotate copy plus createScaledBitmap plus a new IntArray on every frame. Not thread safe: each thread
 * that prepares frames owns its own scaler.
 */
class FrameScaler {
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val m = Matrix()
    private val r = RectF()
    private var bmp: Bitmap? = null
    private var canvas: Canvas? = null
    private var px = IntArray(0)

    /** Upright size of a source of w x h rotated by rotation degrees (0, 90, 180, 270). */
    fun upright(w: Int, h: Int, rotation: Int): Pair<Int, Int> = if (rotation % 180 == 0) Pair(w, h) else Pair(h, w)

    /** ARGB pixels (row major, tw x th, the array may be longer) of the upright source scaled to tw x th. */
    fun pixels(src: Bitmap, rotation: Int, tw: Int, th: Int): IntArray {
        var b = bmp
        if (b == null || b.width != tw || b.height != th) {
            b?.recycle()
            b = Bitmap.createBitmap(tw, th, Bitmap.Config.ARGB_8888)
            bmp = b
            canvas = Canvas(b)
        }
        if (px.size < tw * th) px = IntArray(tw * th)
        m.reset()
        if (rotation != 0) m.postRotate(rotation.toFloat())
        r.set(0f, 0f, src.width.toFloat(), src.height.toFloat())
        m.mapRect(r)
        m.postTranslate(-r.left, -r.top)
        m.postScale(tw / r.width(), th / r.height())
        canvas!!.drawBitmap(src, m, paint)
        b.getPixels(px, 0, tw, 0, 0, tw, th)
        return px
    }
}
