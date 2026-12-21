package com.redblue.privacyshield.ui

import android.graphics.Bitmap
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CompareArrows
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.redblue.privacyshield.model.NormalizedBox
import kotlin.math.roundToInt

/**
 * Interactive Before/After split comparison canvas with privacy heatmap & bounding-box overlays.
 */
@Composable
fun BeforeAfterCanvas(
    originalBitmap: Bitmap,
    sanitizedBitmap: Bitmap?,
    heatmapBitmap: Bitmap?,
    findings: List<NormalizedBox>,
    showHeatmap: Boolean,
    heatmapAlpha: Float,
    showBoxes: Boolean,
    onToggleHeatmap: () -> Unit,
    onHeatmapAlphaChange: (Float) -> Unit,
    onToggleBoxes: () -> Unit,
    modifier: Modifier = Modifier,
) {
    var splitFraction by remember(originalBitmap, sanitizedBitmap) { mutableFloatStateOf(0.5f) }
    var canvasWidthPx by remember { mutableFloatStateOf(1f) }
    val aspect = (originalBitmap.width.toFloat() / originalBitmap.height.coerceAtLeast(1).toFloat())
        .coerceIn(0.65f, 1.85f)

    val originalImage = remember(originalBitmap) { originalBitmap.asImageBitmap() }
    val sanitizedImage = remember(sanitizedBitmap) { sanitizedBitmap?.asImageBitmap() }
    val heatmapImage = remember(heatmapBitmap) { heatmapBitmap?.asImageBitmap() }

    Column(modifier = modifier.fillMaxWidth()) {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .aspectRatio(aspect)
                .clip(RoundedCornerShape(16.dp))
                .background(Color(0xFF0E1528))
                .border(1.dp, Color(0xFF253252), RoundedCornerShape(16.dp))
                .onSizeChanged { size ->
                    canvasWidthPx = size.width.coerceAtLeast(1).toFloat()
                }
                .pointerInput(sanitizedBitmap != null) {
                    if (sanitizedBitmap != null) {
                        detectHorizontalDragGestures { change, dragAmount ->
                            change.consume()
                            splitFraction = (splitFraction + dragAmount / canvasWidthPx).coerceIn(0.05f, 0.95f)
                        }
                    }
                },
        ) {
            // Base layer: Sanitized image (right side) or Original if not yet sanitized
            Image(
                bitmap = sanitizedImage ?: originalImage,
                contentDescription = "脱敏结果画布",
                contentScale = ContentScale.Fit,
                modifier = Modifier.fillMaxSize(),
            )

            // Left clipped layer: Original image for split comparison
            if (sanitizedImage != null) {
                Image(
                    bitmap = originalImage,
                    contentDescription = "脱敏前原图",
                    contentScale = ContentScale.Fit,
                    modifier = Modifier
                        .fillMaxSize()
                        .drawWithContent {
                            clipRect(right = size.width * splitFraction) {
                                this@drawWithContent.drawContent()
                            }
                        },
                )
            }

            // Optional privacy heatmap overlay
            if (showHeatmap && heatmapImage != null) {
                Image(
                    bitmap = heatmapImage,
                    contentDescription = "隐私风险热力图",
                    contentScale = ContentScale.Fit,
                    alpha = heatmapAlpha.coerceIn(0.1f, 0.95f),
                    modifier = Modifier.fillMaxSize(),
                )
            }

            // Optional semantic risk bounding boxes & split divider line
            Canvas(modifier = Modifier.fillMaxSize()) {
                if (showBoxes && findings.isNotEmpty()) {
                    // Compute fitted image rect inside canvas (ContentScale.Fit)
                    val imgRatio = originalBitmap.width.toFloat() / originalBitmap.height.coerceAtLeast(1)
                    val boxRatio = size.width / size.height.coerceAtLeast(1f)
                    val drawW: Float
                    val drawH: Float
                    val offX: Float
                    val offY: Float
                    if (imgRatio > boxRatio) {
                        drawW = size.width
                        drawH = size.width / imgRatio
                        offX = 0f
                        offY = (size.height - drawH) * 0.5f
                    } else {
                        drawH = size.height
                        drawW = size.height * imgRatio
                        offX = (size.width - drawW) * 0.5f
                        offY = 0f
                    }

                    for (b in findings) {
                        val left = offX + b.x1 * drawW
                        val top = offY + b.y1 * drawH
                        val w = (b.x2 - b.x1) * drawW
                        val h = (b.y2 - b.y1) * drawH
                        val strokeColor = if (b.riskScore >= 0.7f) Color(0xFFFF4D6D) else Color(0xFFFFB703)
                        drawRect(
                            color = strokeColor.copy(alpha = 0.16f),
                            topLeft = Offset(left, top),
                            size = Size(w, h),
                        )
                        drawRect(
                            color = strokeColor,
                            topLeft = Offset(left, top),
                            size = Size(w, h),
                            style = Stroke(width = 3f),
                        )
                    }
                }

                if (sanitizedImage != null) {
                    val splitX = size.width * splitFraction
                    drawLine(
                        color = Color(0xFF38BDF8),
                        start = Offset(splitX, 0f),
                        end = Offset(splitX, size.height),
                        strokeWidth = 4f,
                    )
                }
            }

            // Draggable center handle when sanitized result exists
            if (sanitizedImage != null) {
                Box(
                    modifier = Modifier
                        .align(Alignment.CenterStart)
                        .padding(start = 0.dp)
                        .fillMaxSize(),
                ) {
                    val handleOffsetX = (canvasWidthPx * splitFraction).roundToInt() - 42
                    Box(
                        contentAlignment = Alignment.Center,
                        modifier = Modifier
                            .align(Alignment.CenterStart)
                            .padding(start = 0.dp)
                            .size(34.dp)
                            .let { mod ->
                                mod.offsetPx(x = handleOffsetX.coerceAtLeast(4), y = 0)
                            }
                            .clip(CircleShape)
                            .background(Color(0xFF0EA5E9))
                            .border(2.dp, Color.White, CircleShape),
                    ) {
                        Icon(
                            imageVector = Icons.Default.CompareArrows,
                            contentDescription = "拖动对比",
                            tint = Color.White,
                            modifier = Modifier.size(18.dp),
                        )
                    }
                }
            }

            // Corner badges
            BadgeTag(
                text = if (sanitizedImage != null) "原图 (左)" else "待检测原图",
                bg = Color(0xB80F172A),
                modifier = Modifier
                    .align(Alignment.TopStart)
                    .padding(10.dp),
            )
            if (sanitizedImage != null) {
                BadgeTag(
                    text = "脱敏后 (右)",
                    bg = Color(0xCC0369A1),
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .padding(10.dp),
                )
            }
            if (showHeatmap && heatmapImage != null) {
                BadgeTag(
                    text = "热力图叠加 ${(heatmapAlpha * 100).toInt()}%",
                    bg = Color(0xCC991B1B),
                    modifier = Modifier
                        .align(Alignment.BottomStart)
                        .padding(10.dp),
                )
            }
        }

        Spacer(modifier = Modifier.height(8.dp))

        // Overlay control bar
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            FilterChip(
                selected = showHeatmap,
                onClick = onToggleHeatmap,
                enabled = heatmapBitmap != null,
                label = { Text("热力图叠加", fontSize = 12.sp) },
            )
            FilterChip(
                selected = showBoxes,
                onClick = onToggleBoxes,
                enabled = findings.isNotEmpty(),
                label = { Text("风险框 (${findings.size})", fontSize = 12.sp) },
            )
            if (showHeatmap && heatmapBitmap != null) {
                Slider(
                    value = heatmapAlpha,
                    onValueChange = onHeatmapAlphaChange,
                    valueRange = 0.15f..0.90f,
                    colors = SliderDefaults.colors(
                        thumbColor = Color(0xFFFF4D6D),
                        activeTrackColor = Color(0xFFFF4D6D),
                    ),
                    modifier = Modifier.weight(1f),
                )
            }
        }
    }
}

@Composable
private fun BadgeTag(
    text: String,
    bg: Color,
    modifier: Modifier = Modifier,
) {
    Box(
        modifier = modifier
            .clip(RoundedCornerShape(8.dp))
            .background(bg)
            .padding(horizontal = 8.dp, vertical = 4.dp),
    ) {
        Text(
            text = text,
            color = Color.White,
            fontSize = 11.sp,
            fontWeight = FontWeight.SemiBold,
        )
    }
}

private fun Modifier.offsetPx(x: Int, y: Int): Modifier =
    this.offset { IntOffset(x, y) }
