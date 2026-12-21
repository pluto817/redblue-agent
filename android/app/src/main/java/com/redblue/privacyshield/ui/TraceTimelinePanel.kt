package com.redblue.privacyshield.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.redblue.privacyshield.model.AdversarialSummary
import com.redblue.privacyshield.model.SseTraceEvent
import com.redblue.privacyshield.model.TraceStage
import java.util.Locale

@Composable
fun SummaryMetricsBar(
    summary: AdversarialSummary,
    modifier: Modifier = Modifier,
) {
    Row(
        modifier = modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        MetricTile(
            label = "风险变化",
            value = "${fmt2(summary.initialRiskScore)} → ${fmt2(summary.finalRiskScore)}",
            accent = if (summary.retestPassed) Color(0xFF22C55E) else Color(0xFFF59E0B),
            modifier = Modifier.weight(1.25f),
        )
        MetricTile(
            label = "画质 SSIM",
            value = summary.ssimFull?.let { fmt2(it) } ?: "离线兜底",
            accent = Color(0xFF38BDF8),
            modifier = Modifier.weight(1f),
        )
        MetricTile(
            label = "复测裁决",
            value = if (summary.isOfflineFallback) {
                "本地兜底"
            } else if (summary.retestPassed) {
                "通过 (${summary.totalRounds}轮)"
            } else {
                "达上限"
            },
            accent = if (summary.retestPassed) Color(0xFF22C55E) else Color(0xFFFFB703),
            modifier = Modifier.weight(1f),
        )
    }
}

@Composable
private fun MetricTile(
    label: String,
    value: String,
    accent: Color,
    modifier: Modifier = Modifier,
) {
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(12.dp))
            .background(Color(0xFF131C31))
            .border(1.dp, accent.copy(alpha = 0.35f), RoundedCornerShape(12.dp))
            .padding(horizontal = 10.dp, vertical = 8.dp),
    ) {
        Text(text = label, color = Color(0xFF94A3B8), fontSize = 11.sp)
        Spacer(modifier = Modifier.height(2.dp))
        Text(
            text = value,
            color = accent,
            fontSize = 13.sp,
            fontWeight = FontWeight.Bold,
            maxLines = 1,
        )
    }
}

@Composable
fun TraceTimelinePanel(
    events: List<SseTraceEvent>,
    isRunning: Boolean,
    modifier: Modifier = Modifier,
) {
    Column(
        modifier = modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(14.dp))
            .background(Color(0xFF0F172A))
            .border(1.dp, Color(0xFF1E293B), RoundedCornerShape(14.dp))
            .padding(12.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = "SSE 实时攻防推演 Trace",
                color = Color(0xFFF8FAFC),
                fontSize = 14.sp,
                fontWeight = FontWeight.Bold,
            )
            Text(
                text = if (isRunning) "● 流式推演中..." else "共 ${events.size} 条记录",
                color = if (isRunning) Color(0xFF38BDF8) else Color(0xFF94A3B8),
                fontSize = 11.sp,
            )
        }

        Spacer(modifier = Modifier.height(8.dp))

        if (events.isEmpty()) {
            Text(
                text = "选择图片或通过系统“分享”拦截图片后，此处将实时展示端侧初筛、红队攻击、蓝队脱敏与异构复测的全链路 Trace。",
                color = Color(0xFF64748B),
                fontSize = 12.sp,
                lineHeight = 18.sp,
            )
        } else {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                events.forEach { ev ->
                    TraceEventCard(ev)
                }
            }
        }
    }
}

@Composable
private fun TraceEventCard(event: SseTraceEvent) {
    val accent = when (event.stage) {
        TraceStage.RED_ATTACK -> Color(0xFFFF4D6D)
        TraceStage.BLUE_DEFEND -> Color(0xFF38BDF8)
        TraceStage.HETERO_RETEST -> Color(0xFFA855F7)
        TraceStage.DECISION -> Color(0xFFF59E0B)
        TraceStage.COMPLETED -> Color(0xFF22C55E)
        TraceStage.OFFLINE_FALLBACK -> Color(0xFFFB923C)
        TraceStage.EXIF -> Color(0xFF14B8A6)
        TraceStage.TRIAGE -> Color(0xFF6366F1)
        TraceStage.ERROR -> Color(0xFFEF4444)
        TraceStage.SESSION -> Color(0xFF64748B)
    }

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(10.dp))
            .background(Color(0xFF162036))
            .border(1.dp, accent.copy(alpha = 0.28f), RoundedCornerShape(10.dp))
            .padding(10.dp),
        verticalAlignment = Alignment.Top,
    ) {
        Box(
            modifier = Modifier
                .padding(top = 4.dp)
                .size(8.dp)
                .clip(CircleShape)
                .background(accent),
        )
        Spacer(modifier = Modifier.width(10.dp))
        Column(modifier = Modifier.weight(1f)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = event.title,
                    color = Color(0xFFF1F5F9),
                    fontSize = 13.sp,
                    fontWeight = FontWeight.SemiBold,
                )
                Text(
                    text = event.timestampLabel,
                    color = Color(0xFF64748B),
                    fontSize = 10.sp,
                )
            }
            Spacer(modifier = Modifier.height(3.dp))
            Text(
                text = event.detail,
                color = Color(0xFFCBD5E1),
                fontSize = 12.sp,
                lineHeight = 16.sp,
            )
        }
    }
}

private fun fmt2(v: Float): String = String.format(Locale.US, "%.2f", v)
