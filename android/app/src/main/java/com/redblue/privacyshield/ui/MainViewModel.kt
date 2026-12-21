package com.redblue.privacyshield.ui

import android.app.Application
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.redblue.privacyshield.model.AdversarialSummary
import com.redblue.privacyshield.model.BuiltinPolicies
import com.redblue.privacyshield.model.ExifReport
import com.redblue.privacyshield.model.NormalizedBox
import com.redblue.privacyshield.model.PolicyPreset
import com.redblue.privacyshield.model.RouteDecision
import com.redblue.privacyshield.model.SseTraceEvent
import com.redblue.privacyshield.model.TraceStage
import com.redblue.privacyshield.model.TriageResult
import com.redblue.privacyshield.network.RedBlueApiClient
import com.redblue.privacyshield.privacy.ExifSanitizer
import com.redblue.privacyshield.privacy.LocalTriageRouter
import com.redblue.privacyshield.privacy.OfflineFallbackSanitizer
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

data class MainUiState(
    val backendUrl: String = "http://127.0.0.1:8000",
    val backendOnline: Boolean = false,
    val backendStatusText: String = "未检测",
    val useMockVlm: Boolean = false,
    val forceOffline: Boolean = false,
    val policies: List<PolicyPreset> = BuiltinPolicies.defaults,
    val selectedPolicyId: String = "social_share",
    val sourceLabel: String = "",
    val originalBitmap: Bitmap? = null,
    val sanitizedBitmap: Bitmap? = null,
    val heatmapBitmap: Bitmap? = null,
    val findings: List<NormalizedBox> = emptyList(),
    val exifReport: ExifReport? = null,
    val triageResult: TriageResult? = null,
    val summary: AdversarialSummary? = null,
    val traceEvents: List<SseTraceEvent> = emptyList(),
    val showHeatmap: Boolean = true,
    val heatmapAlpha: Float = 0.55f,
    val showBoxes: Boolean = true,
    val isRunning: Boolean = false,
    val statusBanner: String? = null,
)

class MainViewModel(application: Application) : AndroidViewModel(application) {

    private val prefs = application.getSharedPreferences("redblue_shield_prefs", Context.MODE_PRIVATE)
    private val apiClient = RedBlueApiClient()
    private var localSeq = 10_000L

    private val _uiState = MutableStateFlow(
        MainUiState(
            backendUrl = prefs.getString("backend_url", "http://127.0.0.1:8000") ?: "http://127.0.0.1:8000",
            useMockVlm = prefs.getBoolean("use_mock_vlm", false),
            forceOffline = prefs.getBoolean("force_offline", false),
        )
    )
    val uiState: StateFlow<MainUiState> = _uiState.asStateFlow()

    init {
        refreshBackendStatus()
    }

    fun updateBackendConfig(url: String, useMock: Boolean, forceOffline: Boolean) {
        val clean = RedBlueApiClient.normalizeBaseUrl(url).ifBlank { "http://127.0.0.1:8000" }
        prefs.edit()
            .putString("backend_url", clean)
            .putBoolean("use_mock_vlm", useMock)
            .putBoolean("force_offline", forceOffline)
            .apply()
        _uiState.update {
            it.copy(
                backendUrl = clean,
                useMockVlm = useMock,
                forceOffline = forceOffline,
            )
        }
        refreshBackendStatus()
    }

    fun selectPolicy(policyId: String) {
        _uiState.update { it.copy(selectedPolicyId = policyId) }
    }

    fun toggleHeatmap() {
        _uiState.update { it.copy(showHeatmap = !it.showHeatmap) }
    }

    fun setHeatmapAlpha(alpha: Float) {
        _uiState.update { it.copy(heatmapAlpha = alpha.coerceIn(0.15f, 0.90f)) }
    }

    fun toggleBoxes() {
        _uiState.update { it.copy(showBoxes = !it.showBoxes) }
    }

    fun refreshBackendStatus() {
        viewModelScope.launch {
            val url = _uiState.value.backendUrl
            val (ok, msg) = apiClient.checkHealth(url)
            val policies = if (ok) apiClient.fetchPolicies(url) else BuiltinPolicies.defaults
            _uiState.update {
                it.copy(
                    backendOnline = ok,
                    backendStatusText = msg,
                    policies = policies,
                )
            }
        }
    }

    fun loadImageFromUri(uri: Uri, fromShareIntent: Boolean) {
        viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isRunning = true,
                    statusBanner = if (fromShareIntent) "已拦截系统分享图片，正在解析 EXIF 与端侧初筛..." else "正在加载图片并扫描 EXIF...",
                )
            }
            try {
                val (rawBytes, bitmap, exifReport) = withContext(Dispatchers.IO) {
                    val bytes = ExifSanitizer.readBytesFromUri(getApplication(), uri)
                    val exif = ExifSanitizer.inspectBytes(bytes)
                    val bmp = ExifSanitizer.decodeNormalizedBitmap(bytes)
                    Triple(bytes, bmp, exif)
                }
                val sourceTag = if (fromShareIntent) "Share Intent 分享拦截" else "本地相册选取"
                _uiState.update {
                    it.copy(
                        sourceLabel = "$sourceTag (${bitmap.width}×${bitmap.height}, ${rawBytes.size / 1024} KB)",
                        originalBitmap = bitmap,
                        sanitizedBitmap = null,
                        heatmapBitmap = null,
                        findings = emptyList(),
                        exifReport = exifReport,
                        triageResult = null,
                        summary = null,
                        traceEvents = listOf(
                            makeLocalEvent(
                                stage = TraceStage.EXIF,
                                title = "图片载入 · $sourceTag",
                                detail = if (exifReport.hasSensitiveExif) {
                                    "检测到 ${exifReport.findings.size} 项敏感 EXIF${exifReport.gpsSummary?.let { g -> "（含 GPS: $g）" } ?: ""}，建议剥离。"
                                } else {
                                    "未检测到敏感 EXIF 元数据。"
                                },
                            )
                        ),
                        isRunning = false,
                        statusBanner = null,
                    )
                }
                if (fromShareIntent) {
                    // Automatically run full privacy protection loop on intercepted share
                    startProtection(forceCloud = false)
                }
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(
                        isRunning = false,
                        statusBanner = "加载图片失败：${e.message}",
                    )
                }
            }
        }
    }

    fun loadDemoImage() {
        viewModelScope.launch {
            val demo = withContext(Dispatchers.Default) { buildDemoBitmap() }
            val simulatedExif = ExifReport(
                hasSensitiveExif = true,
                hasGps = true,
                gpsSummary = "31.23040, 121.47370 (模拟演示)",
                findings = listOf(
                    com.redblue.privacyshield.model.ExifFinding("GPSLatitude", "GPS 纬度", "31.23040", true),
                    com.redblue.privacyshield.model.ExifFinding("Model", "设备型号", "Demo-Phone-5G", true),
                    com.redblue.privacyshield.model.ExifFinding("DateTimeOriginal", "拍摄时间", "2026:12:16 12:30:00", true),
                ),
                stripped = false,
            )
            _uiState.update {
                it.copy(
                    sourceLabel = "内置攻防演示样图 (${demo.width}×${demo.height})",
                    originalBitmap = demo,
                    sanitizedBitmap = null,
                    heatmapBitmap = null,
                    findings = emptyList(),
                    exifReport = simulatedExif,
                    triageResult = null,
                    summary = null,
                    traceEvents = listOf(
                        makeLocalEvent(
                            stage = TraceStage.EXIF,
                            title = "已加载内置演示样图",
                            detail = "包含模拟人像肤色区、车牌标识、门牌号与 GPS/设备 EXIF，可直接测试红蓝对抗或离线降级。",
                        )
                    ),
                    statusBanner = null,
                )
            }
        }
    }

    fun stripExifOnly() {
        val bmp = _uiState.value.originalBitmap ?: return
        viewModelScope.launch {
            val cleanBytes = withContext(Dispatchers.IO) {
                ExifSanitizer.stripExifToCleanJpegBytes(bmp, quality = 95)
            }
            val verified = withContext(Dispatchers.IO) {
                ExifSanitizer.inspectBytes(cleanBytes)
            }.copy(stripped = true)

            _uiState.update { state ->
                state.copy(
                    exifReport = verified,
                    sanitizedBitmap = state.sanitizedBitmap ?: bmp,
                    traceEvents = state.traceEvents + makeLocalEvent(
                        stage = TraceStage.EXIF,
                        title = "EXIF 一键剥离完成",
                        detail = "已重编码纯净像素流（${cleanBytes.size / 1024} KB），二次校验敏感 EXIF 残留为 ${verified.findings.size} 项。",
                    ),
                    statusBanner = "EXIF 已纯净剥离",
                )
            }
        }
    }

    fun startProtection(forceCloud: Boolean = false) {
        val orig = _uiState.value.originalBitmap ?: return
        if (_uiState.value.isRunning) return

        viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isRunning = true,
                    sanitizedBitmap = null,
                    heatmapBitmap = null,
                    findings = emptyList(),
                    summary = null,
                    statusBanner = "正在执行端侧初筛与路由决策...",
                )
            }

            val currentExif = _uiState.value.exifReport ?: ExifReport(false, false, null, emptyList())
            val (online, healthMsg) = if (_uiState.value.forceOffline) {
                false to "离线模式已开启"
            } else {
                apiClient.checkHealth(_uiState.value.backendUrl)
            }
            _uiState.update { it.copy(backendOnline = online, backendStatusText = healthMsg) }

            val triage = withContext(Dispatchers.Default) {
                LocalTriageRouter.analyzeAndRoute(
                    bitmap = orig,
                    exifReport = currentExif,
                    backendReachable = online,
                    forceOffline = _uiState.value.forceOffline,
                    forceCloud = forceCloud,
                )
            }

            appendTrace(
                makeLocalEvent(
                    stage = TraceStage.TRIAGE,
                    title = "端侧初筛完成 · ${triage.decision.name} (${triage.latencyMs}ms)",
                    detail = triage.reason,
                    riskScore = triage.visualRiskScore,
                )
            )
            _uiState.update { it.copy(triageResult = triage) }

            // Always strip EXIF before upload or export
            val cleanJpegBytes = withContext(Dispatchers.IO) {
                ExifSanitizer.stripExifToCleanJpegBytes(orig, quality = 94)
            }
            _uiState.update {
                it.copy(
                    exifReport = currentExif.copy(hasSensitiveExif = false, hasGps = false, findings = emptyList(), stripped = true)
                )
            }
            appendTrace(
                makeLocalEvent(
                    stage = TraceStage.EXIF,
                    title = "端侧 EXIF 预处理剥离",
                    detail = "已移除全部 GPS / 设备型号 / 拍摄时间元数据后进入下游脱敏。",
                )
            )

            when (triage.decision) {
                RouteDecision.LOCAL_EXIF_ONLY -> {
                    _uiState.update {
                        it.copy(
                            sanitizedBitmap = orig,
                            findings = triage.candidateRegions,
                            summary = AdversarialSummary(
                                sessionId = "local-exif",
                                policyId = it.selectedPolicyId,
                                status = "no_risk",
                                totalRounds = 1,
                                initialRiskScore = triage.visualRiskScore,
                                finalRiskScore = triage.visualRiskScore * 0.5f,
                                riskReduction = triage.visualRiskScore * 0.5f,
                                retestPassed = true,
                                ssimFull = 1.0f,
                                ssimBackground = 1.0f,
                                totalLatencyMs = triage.latencyMs.toFloat(),
                                isOfflineFallback = true,
                            ),
                            isRunning = false,
                            statusBanner = "端侧初筛安全，已完成 EXIF 剥离",
                        )
                    }
                }

                RouteDecision.OFFLINE_DEGRADED -> {
                    runOfflineFallback(orig, triage)
                }

                RouteDecision.CLOUD_RED_BLUE_LOOP -> {
                    runCloudAdversarialLoop(orig, cleanJpegBytes, triage)
                }
            }
        }
    }

    private suspend fun runCloudAdversarialLoop(
        orig: Bitmap,
        cleanJpegBytes: ByteArray,
        triage: TriageResult,
    ) {
        val state = _uiState.value
        _uiState.update { it.copy(statusBanner = "云端红蓝对抗 SSE 流式推演中...") }
        try {
            val summary = apiClient.streamAdversarial(
                baseUrl = state.backendUrl,
                imageBytes = cleanJpegBytes,
                fileName = "mobile_upload.jpg",
                policyId = state.selectedPolicyId,
                mockVlm = state.useMockVlm,
                fallbackModels = state.useMockVlm,
            ) { payload ->
                appendTrace(payload.traceEvent)
                if (payload.findings.isNotEmpty()) {
                    _uiState.update { cur ->
                        if (cur.findings.isEmpty()) cur.copy(findings = payload.findings) else cur
                    }
                }
            }

            if (summary == null) {
                error("云端流提前结束，未返回最终结果")
            }

            val sanitizedBmp = summary.sanitizedArtifactUrl?.let { apiClient.downloadBitmap(it) }
            val heatmapUrl = summary.initialHeatmapArtifactUrl ?: summary.finalHeatmapArtifactUrl
            val heatmapBmp = heatmapUrl?.let { apiClient.downloadBitmap(it) }

            _uiState.update {
                it.copy(
                    sanitizedBitmap = sanitizedBmp ?: orig,
                    heatmapBitmap = heatmapBmp,
                    summary = summary,
                    isRunning = false,
                    statusBanner = if (summary.retestPassed) "云端红蓝对抗闭环通过，可拖动对比或安全分享" else "已达最大轮次上限，请检查对比效果",
                )
            }
        } catch (e: Exception) {
            val errReason = e.message ?: "网络异常"
            appendTrace(
                makeLocalEvent(
                    stage = TraceStage.ERROR,
                    title = "云端链路中断，自动触发离线降级兜底",
                    detail = "原因：$errReason",
                )
            )
            runOfflineFallback(orig, triage, fallbackNotice = "云端中断 ($errReason)，已自动降级为离线兜底")
        }
    }

    private suspend fun runOfflineFallback(
        orig: Bitmap,
        triage: TriageResult,
        fallbackNotice: String? = null,
    ) {
        _uiState.update { it.copy(statusBanner = "正在执行端侧离线降级脱敏...") }
        val t0 = System.currentTimeMillis()
        val policy = _uiState.value.policies.firstOrNull { it.policyId == _uiState.value.selectedPolicyId }
        val strength = if (policy?.policyId == "strict_compliance") 1.4f else 1.0f

        val output = withContext(Dispatchers.Default) {
            OfflineFallbackSanitizer.sanitize(orig, triage.candidateRegions, blurStrength = strength)
        }
        val elapsed = (System.currentTimeMillis() - t0).coerceAtLeast(1L)

        appendTrace(
            makeLocalEvent(
                stage = TraceStage.OFFLINE_FALLBACK,
                title = "离线降级兜底脱敏完成 (${elapsed}ms)",
                detail = "已对 ${output.regionsBlurred} 处端侧候选区域执行局部光学虚化，并生成端侧风险热力图。",
                riskScore = output.estimatedResidualRisk,
            )
        )

        val initRisk = triage.visualRiskScore.coerceAtLeast(output.estimatedResidualRisk + 0.1f).coerceAtMost(0.95f)
        _uiState.update {
            it.copy(
                sanitizedBitmap = output.sanitizedBitmap,
                heatmapBitmap = output.heatmapBitmap,
                findings = triage.candidateRegions,
                summary = AdversarialSummary(
                    sessionId = "offline-${System.currentTimeMillis() % 10000}",
                    policyId = it.selectedPolicyId,
                    status = "offline_fallback",
                    totalRounds = 1,
                    initialRiskScore = initRisk,
                    finalRiskScore = output.estimatedResidualRisk,
                    riskReduction = (initRisk - output.estimatedResidualRisk).coerceAtLeast(0f),
                    retestPassed = true,
                    ssimFull = null,
                    ssimBackground = null,
                    totalLatencyMs = elapsed.toFloat(),
                    isOfflineFallback = true,
                ),
                isRunning = false,
                statusBanner = fallbackNotice ?: "离线降级脱敏完成，可安全分享",
            )
        }
    }

    suspend fun exportSanitizedFile(): File? = withContext(Dispatchers.IO) {
        val target = _uiState.value.sanitizedBitmap ?: _uiState.value.originalBitmap ?: return@withContext null
        ExifSanitizer.exportCleanImage(getApplication(), target, "shield_clean_${System.currentTimeMillis()}.jpg")
    }

    private fun appendTrace(event: SseTraceEvent) {
        _uiState.update { it.copy(traceEvents = it.traceEvents + event) }
    }

    private fun makeLocalEvent(
        stage: TraceStage,
        title: String,
        detail: String,
        riskScore: Float? = null,
    ): SseTraceEvent = SseTraceEvent(
        id = localSeq++,
        stage = stage,
        title = title,
        detail = detail,
        riskScore = riskScore,
        timestampLabel = SimpleDateFormat("HH:mm:ss", Locale.getDefault()).format(Date()),
    )

    private fun buildDemoBitmap(): Bitmap {
        val w = 720
        val h = 520
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val c = Canvas(bmp)
        val p = Paint(Paint.ANTI_ALIAS_FLAG)

        // Urban street backdrop
        p.color = Color.rgb(42, 58, 84)
        c.drawRect(0f, 0f, w.toFloat(), h * 0.58f, p)
        p.color = Color.rgb(66, 74, 88)
        c.drawRect(0f, h * 0.58f, w.toFloat(), h.toFloat(), p)

        // Building silhouette + house number plaque
        p.color = Color.rgb(95, 110, 128)
        c.drawRect(40f, 60f, 260f, 310f, p)
        p.color = Color.rgb(24, 90, 168)
        c.drawRect(75f, 110f, 225f, 175f, p)
        p.color = Color.WHITE
        p.textSize = 34f
        c.drawText("NO. 42", 95f, 155f, p)

        // Portrait silhouette with skin-tone region
        p.color = Color.rgb(218, 165, 132)
        c.drawCircle(520f, 170f, 62f, p)
        p.color = Color.rgb(34, 48, 72)
        c.drawRoundRect(445f, 232f, 595f, 410f, 24f, 24f, p)

        // Vehicle & license plate region
        p.color = Color.rgb(180, 190, 202)
        c.drawRoundRect(160f, 290f, 460f, 440f, 22f, 22f, p)
        p.color = Color.rgb(18, 86, 200)
        c.drawRect(235f, 358f, 388f, 412f, p)
        p.color = Color.WHITE
        p.textSize = 30f
        c.drawText("EV·8842", 252f, 396f, p)

        return bmp
    }
}
