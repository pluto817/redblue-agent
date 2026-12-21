package com.redblue.privacyshield.privacy

import android.graphics.Bitmap
import com.redblue.privacyshield.model.ExifReport
import com.redblue.privacyshield.model.NormalizedBox
import com.redblue.privacyshield.model.RouteDecision
import com.redblue.privacyshield.model.TriageResult
import kotlin.math.abs

/**
 * Lightweight on-device privacy triage & routing engine.
 * Uses YCbCr skin-tone filtering (rejecting red-brick/wood false positives) and
 * horizontal-stroke density heuristics (detecting white/blue/green license plates & text strips),
 * merging adjacent cells into clean bounding regions.
 */
object LocalTriageRouter {

    private const val GRID_COLS = 16
    private const val GRID_ROWS = 12

    fun analyzeAndRoute(
        bitmap: Bitmap,
        exifReport: ExifReport,
        backendReachable: Boolean,
        forceOffline: Boolean = false,
        forceCloud: Boolean = false,
    ): TriageResult {
        val startMs = System.currentTimeMillis()
        val thumbW = 160
        val thumbH = 120
        val scaled = Bitmap.createScaledBitmap(bitmap, thumbW, thumbH, true)
        val pixels = IntArray(thumbW * thumbH)
        scaled.getPixels(pixels, 0, thumbW, 0, 0, thumbW, thumbH)
        if (scaled !== bitmap) {
            scaled.recycle()
        }

        val (visualScore, candidates) = scorePixelsGrid(pixels, thumbW, thumbH)
        val decision = decideRoute(
            visualRiskScore = visualScore,
            hasSensitiveExif = exifReport.hasSensitiveExif,
            backendReachable = backendReachable,
            forceOffline = forceOffline,
            forceCloud = forceCloud,
        )
        val reason = buildRouteReason(
            decision = decision,
            visualRiskScore = visualScore,
            exifReport = exifReport,
            candidateCount = candidates.size,
            backendReachable = backendReachable,
            forceOffline = forceOffline,
            forceCloud = forceCloud,
        )

        return TriageResult(
            decision = decision,
            reason = reason,
            visualRiskScore = visualScore,
            candidateRegions = candidates,
            backendReachable = backendReachable,
            latencyMs = (System.currentTimeMillis() - startMs).coerceAtLeast(1L),
        )
    }

    /**
     * Pure JVM-testable fine-grid heuristic for face skin patches & license-plate/text strips.
     */
    fun scorePixelsGrid(
        argbPixels: IntArray,
        width: Int,
        height: Int,
    ): Pair<Float, List<NormalizedBox>> {
        if (width <= 4 || height <= 4 || argbPixels.size < width * height) {
            return 0f to emptyList()
        }
        val cellW = (width / GRID_COLS).coerceAtLeast(1)
        val cellH = (height / GRID_ROWS).coerceAtLeast(1)

        val cellKind = Array(GRID_ROWS) { IntArray(GRID_COLS) } // 0=none, 1=face, 2=plate/text
        val cellScore = Array(GRID_ROWS) { FloatArray(GRID_COLS) }
        var maxCellRisk = 0f

        for (gy in 0 until GRID_ROWS) {
            for (gx in 0 until GRID_COLS) {
                val xStart = gx * cellW
                val yStart = gy * cellH
                val xEnd = if (gx == GRID_COLS - 1) width else (xStart + cellW).coerceAtMost(width)
                val yEnd = if (gy == GRID_ROWS - 1) height else (yStart + cellH).coerceAtMost(height)

                var count = 0
                var skinCount = 0
                var brightNeutralCount = 0
                var darkStrokeCount = 0
                var bluePlateCount = 0
                var horizEdgeSum = 0.0
                var vertEdgeSum = 0.0
                var strongHorizTransitions = 0

                for (y in yStart until yEnd) {
                    val rowOffset = y * width
                    for (x in xStart until xEnd) {
                        val c = argbPixels[rowOffset + x]
                        val r = (c shr 16) and 0xFF
                        val g = (c shr 8) and 0xFF
                        val b = c and 0xFF
                        count++

                        // Standard YCbCr conversion for tighter human skin bounds (avoids red brick)
                        val yVal = 0.299 * r + 0.587 * g + 0.114 * b
                        val cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
                        val cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
                        val isHumanSkin = yVal in 95.0..235.0 &&
                            cb in 82.0..124.0 &&
                            cr in 135.0..168.0 &&
                            (r - g) in 12..75 &&
                            g > b

                        if (isHumanSkin) skinCount++

                        // Bright low-saturation background (white/silver/yellow plates & signs)
                        val sat = maxOf(r, g, b) - minOf(r, g, b)
                        if (yVal >= 145.0 && sat <= 45) brightNeutralCount++
                        if (yVal <= 85.0) darkStrokeCount++

                        // Blue/green plate color hint
                        if ((b > 125 && b > r + 40 && b > g + 18) || (g > 135 && g > r + 28 && g > b + 22)) {
                            bluePlateCount++
                        }

                        if (x + 1 < xEnd) {
                            val right = argbPixels[rowOffset + x + 1]
                            val r2 = (right shr 16) and 0xFF
                            val g2 = (right shr 8) and 0xFF
                            val b2 = right and 0xFF
                            val l2 = 0.299 * r2 + 0.587 * g2 + 0.114 * b2
                            val dx = abs(yVal - l2)
                            horizEdgeSum += dx
                            if (dx >= 32.0) strongHorizTransitions++
                        }
                        if (y + 1 < yEnd) {
                            val down = argbPixels[(y + 1) * width + x]
                            val r3 = (down shr 16) and 0xFF
                            val g3 = (down shr 8) and 0xFF
                            val b3 = down and 0xFF
                            val l3 = 0.299 * r3 + 0.587 * g3 + 0.114 * b3
                            vertEdgeSum += abs(yVal - l3)
                        }
                    }
                }

                if (count == 0) continue
                val skinRatio = skinCount.toFloat() / count
                val brightRatio = brightNeutralCount.toFloat() / count
                val darkRatio = darkStrokeCount.toFloat() / count
                val plateColorRatio = bluePlateCount.toFloat() / count
                val meanHorizEdge = (horizEdgeSum / count).toFloat()
                val meanVertEdge = (vertEdgeSum / count).toFloat()
                val transitionRatio = strongHorizTransitions.toFloat() / count

                // Real faces have smooth skin (low internal edge clutter); brick walls have high edge clutter
                val isFaceLike = skinRatio >= 0.42f && meanHorizEdge < 22f && meanVertEdge < 22f

                // License plates & printed signs have strong horizontal character transitions + bimodal contrast
                val isWhitePlateLike = transitionRatio >= 0.16f &&
                    meanHorizEdge >= 20f &&
                    meanHorizEdge > meanVertEdge * 1.15f &&
                    brightRatio >= 0.22f &&
                    darkRatio >= 0.12f
                val isColorPlateLike = plateColorRatio >= 0.20f && meanHorizEdge >= 18f
                val isPlateOrTextLike = isWhitePlateLike || isColorPlateLike

                val score = when {
                    isPlateOrTextLike -> (0.62f + transitionRatio * 0.9f).coerceAtMost(0.94f)
                    isFaceLike -> (0.58f + skinRatio * 0.35f).coerceAtMost(0.92f)
                    else -> ((meanHorizEdge / 140f) * 0.28f).coerceAtMost(0.28f)
                }
                if (score > maxCellRisk) maxCellRisk = score

                if (isPlateOrTextLike) {
                    cellKind[gy][gx] = 2
                    cellScore[gy][gx] = score
                } else if (isFaceLike) {
                    cellKind[gy][gx] = 1
                    cellScore[gy][gx] = score
                }
            }
        }

        // Merge adjacent cells of the same kind into unified bounding boxes
        val visited = Array(GRID_ROWS) { BooleanArray(GRID_COLS) }
        val mergedBoxes = mutableListOf<NormalizedBox>()
        val dirs = arrayOf(intArrayOf(1, 0), intArrayOf(-1, 0), intArrayOf(0, 1), intArrayOf(0, -1))

        for (gy in 0 until GRID_ROWS) {
            for (gx in 0 until GRID_COLS) {
                val kind = cellKind[gy][gx]
                if (kind == 0 || visited[gy][gx]) continue

                var minGx = gx
                var maxGx = gx
                var minGy = gy
                var maxGy = gy
                var peakScore = cellScore[gy][gx]
                val queue = ArrayDeque<Pair<Int, Int>>()
                queue.add(gy to gx)
                visited[gy][gx] = true

                while (queue.isNotEmpty()) {
                    val (cy, cx) = queue.removeFirst()
                    if (cx < minGx) minGx = cx
                    if (cx > maxGx) maxGx = cx
                    if (cy < minGy) minGy = cy
                    if (cy > maxGy) maxGy = cy
                    if (cellScore[cy][cx] > peakScore) peakScore = cellScore[cy][cx]

                    for (d in dirs) {
                        val ny = cy + d[0]
                        val nx = cx + d[1]
                        if (ny in 0 until GRID_ROWS && nx in 0 until GRID_COLS &&
                            !visited[ny][nx] && cellKind[ny][nx] == kind
                        ) {
                            visited[ny][nx] = true
                            queue.add(ny to nx)
                        }
                    }
                }

                val x1 = (minGx.toFloat() / GRID_COLS).coerceIn(0f, 0.96f)
                val y1 = (minGy.toFloat() / GRID_ROWS).coerceIn(0f, 0.96f)
                val x2 = ((maxGx + 1).toFloat() / GRID_COLS).coerceIn(x1 + 0.04f, 1f)
                val y2 = ((maxGy + 1).toFloat() / GRID_ROWS).coerceIn(y1 + 0.04f, 1f)

                mergedBoxes.add(
                    NormalizedBox(
                        x1 = x1,
                        y1 = y1,
                        x2 = x2,
                        y2 = y2,
                        category = if (kind == 1) "face" else "license_plate",
                        label = if (kind == 1) "端侧初筛人像候选" else "端侧初筛车牌/文本候选",
                        riskScore = peakScore,
                    )
                )
            }
        }

        val topCandidates = mergedBoxes
            .sortedByDescending { it.riskScore }
            .take(5)

        val overallVisual = if (topCandidates.isEmpty()) {
            maxCellRisk
        } else {
            (0.70f * topCandidates.first().riskScore + 0.30f * (topCandidates.size / 5f)).coerceIn(0f, 1f)
        }
        return overallVisual to topCandidates
    }

    fun decideRoute(
        visualRiskScore: Float,
        hasSensitiveExif: Boolean,
        backendReachable: Boolean,
        forceOffline: Boolean = false,
        forceCloud: Boolean = false,
    ): RouteDecision {
        if (forceOffline) return RouteDecision.OFFLINE_DEGRADED
        if (forceCloud) {
            return if (backendReachable) RouteDecision.CLOUD_RED_BLUE_LOOP else RouteDecision.OFFLINE_DEGRADED
        }
        if (visualRiskScore < 0.30f && hasSensitiveExif) {
            return RouteDecision.LOCAL_EXIF_ONLY
        }
        if (visualRiskScore < 0.22f && !hasSensitiveExif) {
            return RouteDecision.LOCAL_EXIF_ONLY
        }
        return if (backendReachable) {
            RouteDecision.CLOUD_RED_BLUE_LOOP
        } else {
            RouteDecision.OFFLINE_DEGRADED
        }
    }

    private fun buildRouteReason(
        decision: RouteDecision,
        visualRiskScore: Float,
        exifReport: ExifReport,
        candidateCount: Int,
        backendReachable: Boolean,
        forceOffline: Boolean,
        forceCloud: Boolean,
    ): String {
        val scoreStr = String.format("%.2f", visualRiskScore)
        return when (decision) {
            RouteDecision.LOCAL_EXIF_ONLY ->
                "端侧视觉初筛低风险 ($scoreStr)，无需上传云端；已触发本地 EXIF 零延迟剥离。"
            RouteDecision.CLOUD_RED_BLUE_LOOP ->
                if (forceCloud) {
                    "已手动指定云端红蓝对抗闭环（端侧检出 $candidateCount 处候选，视觉分 $scoreStr）。"
                } else {
                    "端侧检出 $candidateCount 处视觉敏感候选（视觉分 $scoreStr，EXIF=${if (exifReport.hasSensitiveExif) "含敏感标签" else "无"}），路由至云端红蓝闭环。"
                }
            RouteDecision.OFFLINE_DEGRADED ->
                if (forceOffline) {
                    "已开启离线模式，切换至端侧兜底脱敏（EXIF 剥离 + $candidateCount 处局部虚化）。"
                } else if (!backendReachable) {
                    "后端暂不可达，自动降级为端侧离线兜底脱敏（视觉分 $scoreStr，候选 $candidateCount 处）。"
                } else {
                    "已启用端侧离线降级兜底脱敏。"
                }
        }
    }
}
