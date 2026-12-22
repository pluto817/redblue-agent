package com.redblue.privacyshield.model

data class PolicyPreset(
    val policyId: String,
    val name: String,
    val description: String,
    val riskThreshold: Float,
    val minSsim: Float,
    val maxRounds: Int,
)

data class ExifFinding(
    val tag: String,
    val label: String,
    val value: String,
    val isHighRisk: Boolean,
)

data class ExifReport(
    val hasSensitiveExif: Boolean,
    val hasGps: Boolean,
    val gpsSummary: String?,
    val findings: List<ExifFinding>,
    val stripped: Boolean = false,
)

data class NormalizedBox(
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val category: String,
    val label: String,
    val riskScore: Float,
)

enum class RouteDecision {
    LOCAL_EXIF_ONLY,
    CLOUD_RED_BLUE_LOOP,
    OFFLINE_DEGRADED,
}

data class TriageResult(
    val decision: RouteDecision,
    val reason: String,
    val visualRiskScore: Float,
    val candidateRegions: List<NormalizedBox>,
    val backendReachable: Boolean,
    val latencyMs: Long,
)

enum class TraceStage {
    TRIAGE,
    EXIF,
    SESSION,
    RED_ATTACK,
    BLUE_DEFEND,
    HETERO_RETEST,
    DECISION,
    OFFLINE_FALLBACK,
    COMPLETED,
    ERROR,
}

data class SseTraceEvent(
    val id: Long,
    val stage: TraceStage,
    val title: String,
    val detail: String,
    val roundIndex: Int? = null,
    val riskScore: Float? = null,
    val ssimScore: Float? = null,
    val timestampLabel: String,
)

data class AdversarialSummary(
    val sessionId: String,
    val policyId: String,
    val status: String,
    val totalRounds: Int,
    val initialRiskScore: Float,
    val finalRiskScore: Float,
    val riskReduction: Float,
    val retestPassed: Boolean,
    val ssimFull: Float?,
    val ssimBackground: Float?,
    val totalLatencyMs: Float,
    val isOfflineFallback: Boolean = false,
    val sanitizedArtifactUrl: String? = null,
    val initialHeatmapArtifactUrl: String? = null,
    val finalHeatmapArtifactUrl: String? = null,
)

object BuiltinPolicies {
    val defaults = listOf(
        PolicyPreset(
            policyId = "social_share",
            name = "社交分享均衡模式",
            description = "兼顾社交平台画质与核心隐私防护，人脸与车牌消除、地标与门牌适度光学虚化。",
            riskThreshold = 0.45f,
            minSsim = 0.85f,
            maxRounds = 3,
        ),
        PolicyPreset(
            policyId = "strict_compliance",
            name = "公开广场净界模式",
            description = "面向小红书/B站等公开发布场景的零残余策略，优先无痕消除与多轮升级防护。",
            riskThreshold = 0.25f,
            minSsim = 0.75f,
            maxRounds = 4,
        ),
        PolicyPreset(
            policyId = "portrait_aesthetic",
            name = "人像氛围优先模式",
            description = "面向旅拍与探店人像打卡，优先保障主体构图与单反级景深氛围，边缘干扰标识智能裁剪。",
            riskThreshold = 0.55f,
            minSsim = 0.90f,
            maxRounds = 2,
        ),
    )
}
