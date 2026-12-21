package com.redblue.privacyshield.privacy

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RadialGradient
import android.graphics.Rect
import android.graphics.Shader
import com.redblue.privacyshield.model.NormalizedBox
import kotlin.math.max

data class OfflineSanitizeOutput(
    val sanitizedBitmap: Bitmap,
    val heatmapBitmap: Bitmap,
    val regionsBlurred: Int,
    val estimatedResidualRisk: Float,
)

/**
 * Pure on-device offline fallback sanitizer when backend is unreachable or offline mode is active.
 * Performs fast regional optical blur on candidate risk patches and synthesizes a smooth
 * radial-gradient RGBA privacy heatmap matching each region's exact aspect ratio.
 */
object OfflineFallbackSanitizer {

    fun sanitize(
        source: Bitmap,
        candidateRegions: List<NormalizedBox>,
        blurStrength: Float = 1.0f,
    ): OfflineSanitizeOutput {
        val w = source.width.coerceAtLeast(1)
        val h = source.height.coerceAtLeast(1)
        val result = source.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(result)

        val regions = if (candidateRegions.isNotEmpty()) {
            candidateRegions
        } else {
            listOf(
                NormalizedBox(
                    x1 = 0.25f,
                    y1 = 0.40f,
                    x2 = 0.75f,
                    y2 = 0.68f,
                    category = "other",
                    label = "离线保守脱敏区",
                    riskScore = 0.50f,
                )
            )
        }

        val blurPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        for (box in regions) {
            val left = (box.x1 * w).toInt().coerceIn(0, max(0, w - 2))
            val top = (box.y1 * h).toInt().coerceIn(0, max(0, h - 2))
            val right = (box.x2 * w).toInt().coerceIn(left + 1, w)
            val bottom = (box.y2 * h).toInt().coerceIn(top + 1, h)
            val rw = right - left
            val rh = bottom - top
            if (rw < 4 || rh < 4) continue

            val patch = Bitmap.createBitmap(result, left, top, rw, rh)
            val factor = (10f * blurStrength).toInt().coerceIn(6, 20)
            val smallW = max(2, rw / factor)
            val smallH = max(2, rh / factor)
            val down = Bitmap.createScaledBitmap(patch, smallW, smallH, true)
            val blurred = Bitmap.createScaledBitmap(down, rw, rh, true)
            canvas.drawBitmap(blurred, null, Rect(left, top, right, bottom), blurPaint)
            patch.recycle()
            down.recycle()
            blurred.recycle()
        }

        val heatmap = renderSmoothHeatmapOverlay(w, h, regions)
        val maxOrigRisk = regions.maxOfOrNull { it.riskScore } ?: 0.4f
        val residual = (maxOrigRisk * 0.32f).coerceIn(0.08f, 0.38f)
        return OfflineSanitizeOutput(
            sanitizedBitmap = result,
            heatmapBitmap = heatmap,
            regionsBlurred = regions.size,
            estimatedResidualRisk = residual,
        )
    }

    private fun renderSmoothHeatmapOverlay(
        width: Int,
        height: Int,
        regions: List<NormalizedBox>,
    ): Bitmap {
        val map = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(map)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }

        for (box in regions) {
            val cx = ((box.x1 + box.x2) * 0.5f) * width
            val cy = ((box.y1 + box.y2) * 0.5f) * height
            val rx = (((box.x2 - box.x1) * 0.62f) * width).coerceAtLeast(20f)
            val ry = (((box.y2 - box.y1) * 0.62f) * height).coerceAtLeast(16f)
            val intensity = box.riskScore.coerceIn(0.4f, 1.0f)

            val colors = intArrayOf(
                Color.argb((210 * intensity).toInt(), 239, 35, 60),
                Color.argb((150 * intensity).toInt(), 255, 115, 29),
                Color.argb((80 * intensity).toInt(), 255, 214, 10),
                Color.argb(0, 255, 214, 10),
            )
            val stops = floatArrayOf(0.0f, 0.42f, 0.74f, 1.0f)

            // Elliptical radial gradient aligned to region aspect ratio
            val shader = RadialGradient(0f, 0f, 1f, colors, stops, Shader.TileMode.CLAMP)
            val matrix = Matrix().apply {
                postScale(rx, ry)
                postTranslate(cx, cy)
            }
            shader.setLocalMatrix(matrix)
            paint.shader = shader
            canvas.drawOval(cx - rx, cy - ry, cx + rx, cy + ry, paint)
        }
        paint.shader = null
        return map
    }
}
