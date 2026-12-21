package com.redblue.privacyshield.network

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import com.redblue.privacyshield.model.AdversarialSummary
import com.redblue.privacyshield.model.BuiltinPolicies
import com.redblue.privacyshield.model.NormalizedBox
import com.redblue.privacyshield.model.PolicyPreset
import com.redblue.privacyshield.model.SseTraceEvent
import com.redblue.privacyshield.model.TraceStage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.TimeUnit

data class ParsedSsePayload(
    val traceEvent: SseTraceEvent,
    val findings: List<NormalizedBox> = emptyList(),
    val summary: AdversarialSummary? = null,
)

/**
 * HTTP + SSE streaming client for the FastAPI Red-Blue adversarial backend.
 */
class RedBlueApiClient {

    private val healthClient = OkHttpClient.Builder()
        .connectTimeout(3, TimeUnit.SECONDS)
        .readTimeout(3, TimeUnit.SECONDS)
        .build()

    private val streamClient = OkHttpClient.Builder()
        .connectTimeout(10, TimeUnit.SECONDS)
        .writeTimeout(30, TimeUnit.SECONDS)
        .readTimeout(0, TimeUnit.SECONDS) // Required for long-lived SSE streams
        .build()

    suspend fun checkHealth(baseUrl: String): Pair<Boolean, String> = withContext(Dispatchers.IO) {
        val clean = normalizeBaseUrl(baseUrl)
        try {
            val req = Request.Builder().url("$clean/health").get().build()
            healthClient.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) {
                    return@withContext false to "HTTP ${resp.code}"
                }
                val body = resp.body?.string().orEmpty()
                val json = JSONObject(body)
                val device = json.optString("device", "unknown")
                val count = json.optInt("policies_count", 0)
                true to "在线 ($device · $count 套策略)"
            }
        } catch (e: Exception) {
            false to (e.message ?: "连接失败")
        }
    }

    suspend fun fetchPolicies(baseUrl: String): List<PolicyPreset> = withContext(Dispatchers.IO) {
        val clean = normalizeBaseUrl(baseUrl)
        try {
            val req = Request.Builder().url("$clean/api/v1/policies").get().build()
            healthClient.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) return@withContext BuiltinPolicies.defaults
                val arr = JSONArray(resp.body?.string().orEmpty())
                val parsed = mutableListOf<PolicyPreset>()
                for (i in 0 until arr.length()) {
                    val obj = arr.getJSONObject(i)
                    parsed.add(
                        PolicyPreset(
                            policyId = obj.getString("policy_id"),
                            name = obj.optString("name", obj.getString("policy_id")),
                            description = obj.optString("description", ""),
                            riskThreshold = obj.optDouble("risk_threshold", 0.45).toFloat(),
                            minSsim = obj.optDouble("min_ssim", 0.85).toFloat(),
                            maxRounds = obj.optInt("max_rounds", 3),
                        )
                    )
                }
                parsed.ifEmpty { BuiltinPolicies.defaults }
            }
        } catch (_: Exception) {
            BuiltinPolicies.defaults
        }
    }

    suspend fun streamAdversarial(
        baseUrl: String,
        imageBytes: ByteArray,
        fileName: String,
        policyId: String,
        mockVlm: Boolean,
        fallbackModels: Boolean,
        onEvent: (ParsedSsePayload) -> Unit,
    ): AdversarialSummary? = withContext(Dispatchers.IO) {
        val clean = normalizeBaseUrl(baseUrl)
        val body = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart(
                "file",
                fileName,
                imageBytes.toRequestBody("image/jpeg".toMediaType()),
            )
            .addFormDataPart("policy_id", policyId)
            .addFormDataPart("mock_vlm", mockVlm.toString())
            .addFormDataPart("fallback_models", fallbackModels.toString())
            .build()

        val req = Request.Builder()
            .url("$clean/api/v1/adversarial/stream")
            .header("Accept", "text/event-stream")
            .post(body)
            .build()

        var finalSummary: AdversarialSummary? = null
        var seq = 1L

        streamClient.newCall(req).execute().use { resp ->
            if (!resp.isSuccessful) {
                error("后端返回 HTTP ${resp.code}: ${resp.body?.string().orEmpty().take(160)}")
            }
            val stream = resp.body?.byteStream() ?: error("SSE 响应体为空")
            BufferedReader(InputStreamReader(stream, Charsets.UTF_8)).use { reader ->
                var currentEvent = "message"
                val dataBuffer = StringBuilder()

                while (true) {
                    val line = reader.readLine() ?: break
                    when {
                        line.startsWith("event:") -> {
                            currentEvent = line.removePrefix("event:").trim()
                        }
                        line.startsWith("data:") -> {
                            if (dataBuffer.isNotEmpty()) dataBuffer.append('\n')
                            dataBuffer.append(line.removePrefix("data:").trim())
                        }
                        line.isBlank() -> {
                            if (dataBuffer.isNotEmpty()) {
                                val parsed = parseSseEvent(
                                    eventType = currentEvent,
                                    jsonData = dataBuffer.toString(),
                                    eventId = seq++,
                                    timestampLabel = nowTimeLabel(),
                                    baseUrl = clean,
                                )
                                if (parsed.summary != null) {
                                    finalSummary = parsed.summary
                                }
                                onEvent(parsed)
                                dataBuffer.clear()
                                currentEvent = "message"
                            }
                        }
                    }
                }
                if (dataBuffer.isNotEmpty()) {
                    val parsed = parseSseEvent(
                        eventType = currentEvent,
                        jsonData = dataBuffer.toString(),
                        eventId = seq++,
                        timestampLabel = nowTimeLabel(),
                        baseUrl = clean,
                    )
                    if (parsed.summary != null) finalSummary = parsed.summary
                    onEvent(parsed)
                }
            }
        }
        finalSummary
    }

    suspend fun downloadBitmap(fullUrl: String): Bitmap? = withContext(Dispatchers.IO) {
        try {
            val req = Request.Builder().url(fullUrl).get().build()
            streamClient.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) return@withContext null
                val bytes = resp.body?.bytes() ?: return@withContext null
                BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
            }
        } catch (_: Exception) {
            null
        }
    }

    companion object {
        fun normalizeBaseUrl(raw: String): String = raw.trim().trimEnd('/')

        fun resolveArtifactUrl(baseUrl: String, relativeOrAbsolute: String?): String? {
            if (relativeOrAbsolute.isNullOrBlank()) return null
            return if (relativeOrAbsolute.startsWith("http://") || relativeOrAbsolute.startsWith("https://")) {
                relativeOrAbsolute
            } else {
                normalizeBaseUrl(baseUrl) + (if (relativeOrAbsolute.startsWith("/")) relativeOrAbsolute else "/$relativeOrAbsolute")
            }
        }

        fun parseSseEvent(
            eventType: String,
            jsonData: String,
            eventId: Long,
            timestampLabel: String,
            baseUrl: String = "",
        ): ParsedSsePayload {
            val obj = try {
                JSONObject(jsonData)
            } catch (_: Exception) {
                JSONObject()
            }

            return when (eventType) {
                "session_started" -> {
                    val sid = obj.optString("session_id", "-")
                    val pol = obj.optString("policy_id", "-")
                    val maxR = obj.optInt("max_rounds", 3)
                    ParsedSsePayload(
                        traceEvent = SseTraceEvent(
                            id = eventId,
                            stage = TraceStage.SESSION,
                            title = "对抗会话启动 · $sid",
                            detail = "合规策略：$pol（最大对抗轮次 $maxR 轮）",
                            timestampLabel = timestampLabel,
                        )
                    )
                }
                "red_attack" -> {
                    val round = obj.optInt("round_index", 1)
                    val risk = obj.optDouble("overall_risk_score", 0.0).toFloat()
                    val geo = obj.optDouble("geo_risk_score", 0.0).toFloat()
                    val count = obj.optInt("findings_count", 0)
                    val level = obj.optString("risk_level", "unknown").uppercase(Locale.US)
                    val findings = parseFindings(obj.optJSONArray("findings"))
                    ParsedSsePayload(
                        traceEvent = SseTraceEvent(
                            id = eventId,
                            stage = TraceStage.RED_ATTACK,
                            title = "红队第 $round 轮双路攻击 [$level]",
                            detail = "综合风险 ${fmt(risk)} · 地理泄漏 ${fmt(geo)} · 检出 $count 项语义隐私目标",
                            roundIndex = round,
                            riskScore = risk,
                            timestampLabel = timestampLabel,
                        ),
                        findings = findings,
                    )
                }
                "blue_defend" -> {
                    val round = obj.optInt("round_index", 1)
                    val ops = obj.optJSONArray("operations")
                    val opSummary = buildList {
                        if (ops != null) {
                            for (i in 0 until ops.length()) {
                                val op = ops.getJSONObject(i)
                                if (op.optBoolean("applied", false)) {
                                    add("${op.optString("action")}(${op.optString("backend")})")
                                }
                            }
                        }
                    }.ifEmpty { listOf("无修改") }.joinToString(" + ")
                    val q = obj.optJSONObject("quality")
                    val ssimFull = q?.optDouble("ssim_full", 1.0)?.toFloat()
                    val ssimBg = q?.optDouble("ssim_background", 1.0)?.toFloat()
                    ParsedSsePayload(
                        traceEvent = SseTraceEvent(
                            id = eventId,
                            stage = TraceStage.BLUE_DEFEND,
                            title = "蓝队第 $round 轮精准脱敏",
                            detail = "执行算子：$opSummary · 全局 SSIM ${fmt(ssimFull)} / 背景 SSIM ${fmt(ssimBg)}",
                            roundIndex = round,
                            ssimScore = ssimFull,
                            timestampLabel = timestampLabel,
                        )
                    )
                }
                "hetero_retest" -> {
                    val round = obj.optInt("round_index", 1)
                    val model = obj.optString("vlm_model", "hetero-vlm")
                    val risk = obj.optDouble("overall_risk_score", 0.0).toFloat()
                    val geo = obj.optDouble("geo_risk_score", 0.0).toFloat()
                    val count = obj.optInt("findings_count", 0)
                    ParsedSsePayload(
                        traceEvent = SseTraceEvent(
                            id = eventId,
                            stage = TraceStage.HETERO_RETEST,
                            title = "异构模型第 $round 轮独立复测",
                            detail = "裁判模型 $model · 残余风险 ${fmt(risk)} · 地理风险 ${fmt(geo)} · 残余目标 $count 项",
                            roundIndex = round,
                            riskScore = risk,
                            timestampLabel = timestampLabel,
                        )
                    )
                }
                "round_decision" -> {
                    val round = obj.optInt("round_index", 1)
                    val decision = obj.optString("decision", "-")
                    val reason = obj.optString("reason", "")
                    val passed = obj.optBoolean("retest_passed", false)
                    val badge = if (passed) "合规通过" else if (decision == "escalate_next_round") "升级至下一轮" else "达到轮次上限"
                    ParsedSsePayload(
                        traceEvent = SseTraceEvent(
                            id = eventId,
                            stage = TraceStage.DECISION,
                            title = "第 $round 轮裁决：$badge",
                            detail = reason.ifBlank { decision },
                            roundIndex = round,
                            timestampLabel = timestampLabel,
                        )
                    )
                }
                "completed" -> {
                    val status = obj.optString("status", "passed")
                    val initR = obj.optDouble("initial_risk_score", 0.0).toFloat()
                    val finalR = obj.optDouble("final_risk_score", 0.0).toFloat()
                    val red = obj.optDouble("risk_reduction", 0.0).toFloat()
                    ParsedSsePayload(
                        traceEvent = SseTraceEvent(
                            id = eventId,
                            stage = TraceStage.COMPLETED,
                            title = "对抗闭环完成 [$status]",
                            detail = "风险变化 ${fmt(initR)} → ${fmt(finalR)}（净降幅 ${fmt(red)}）",
                            riskScore = finalR,
                            timestampLabel = timestampLabel,
                        )
                    )
                }
                "result" -> {
                    val artifacts = obj.optJSONObject("artifacts")
                    val quality = obj.optJSONObject("final_quality")
                    val summary = AdversarialSummary(
                        sessionId = obj.optString("session_id", "-"),
                        policyId = obj.optString("policy_id", "social_share"),
                        status = obj.optString("status", "passed"),
                        totalRounds = obj.optInt("total_rounds", 1),
                        initialRiskScore = obj.optDouble("initial_risk_score", 0.0).toFloat(),
                        finalRiskScore = obj.optDouble("final_risk_score", 0.0).toFloat(),
                        riskReduction = obj.optDouble("risk_reduction", 0.0).toFloat(),
                        retestPassed = obj.optBoolean("retest_passed", false),
                        ssimFull = quality?.optDouble("ssim_full")?.toFloat(),
                        ssimBackground = quality?.optDouble("ssim_background")?.toFloat(),
                        totalLatencyMs = obj.optDouble("total_latency_ms", 0.0).toFloat(),
                        isOfflineFallback = false,
                        sanitizedArtifactUrl = resolveArtifactUrl(baseUrl, artifacts?.optString("final_sanitized")),
                        initialHeatmapArtifactUrl = resolveArtifactUrl(baseUrl, artifacts?.optString("initial_heatmap")),
                        finalHeatmapArtifactUrl = resolveArtifactUrl(baseUrl, artifacts?.optString("final_heatmap")),
                    )
                    // Extract round-1 findings if not already captured
                    val roundFindings = mutableListOf<NormalizedBox>()
                    val roundsArr = obj.optJSONArray("rounds")
                    if (roundsArr != null && roundsArr.length() > 0) {
                        val r0 = roundsArr.getJSONObject(0)
                        val red0 = r0.optJSONObject("red_report")
                        roundFindings.addAll(parseFindings(red0?.optJSONArray("findings")))
                    }
                    ParsedSsePayload(
                        traceEvent = SseTraceEvent(
                            id = eventId,
                            stage = TraceStage.COMPLETED,
                            title = "产物已就绪 · 总耗时 ${summary.totalLatencyMs.toInt()} ms",
                            detail = "正在加载脱敏结果图与隐私热力图...",
                            riskScore = summary.finalRiskScore,
                            ssimScore = summary.ssimFull,
                            timestampLabel = timestampLabel,
                        ),
                        findings = roundFindings,
                        summary = summary,
                    )
                }
                "error" -> {
                    ParsedSsePayload(
                        traceEvent = SseTraceEvent(
                            id = eventId,
                            stage = TraceStage.ERROR,
                            title = "后端推演异常",
                            detail = obj.optString("detail", jsonData),
                            timestampLabel = timestampLabel,
                        )
                    )
                }
                else -> {
                    ParsedSsePayload(
                        traceEvent = SseTraceEvent(
                            id = eventId,
                            stage = TraceStage.SESSION,
                            title = "事件：$eventType",
                            detail = jsonData.take(120),
                            timestampLabel = timestampLabel,
                        )
                    )
                }
            }
        }

        private fun parseFindings(arr: JSONArray?): List<NormalizedBox> {
            if (arr == null) return emptyList()
            val list = mutableListOf<NormalizedBox>()
            for (i in 0 until arr.length()) {
                val f = arr.optJSONObject(i) ?: continue
                val box = f.optJSONObject("bbox") ?: continue
                list.add(
                    NormalizedBox(
                        x1 = box.optDouble("x1", 0.0).toFloat().coerceIn(0f, 1f),
                        y1 = box.optDouble("y1", 0.0).toFloat().coerceIn(0f, 1f),
                        x2 = box.optDouble("x2", 1.0).toFloat().coerceIn(0f, 1f),
                        y2 = box.optDouble("y2", 1.0).toFloat().coerceIn(0f, 1f),
                        category = f.optString("category", "other"),
                        label = f.optString("label", "risk"),
                        riskScore = f.optDouble("risk_score", 0.5).toFloat(),
                    )
                )
            }
            return list
        }

        private fun fmt(v: Float?): String = if (v == null || v.isNaN()) "--" else String.format(Locale.US, "%.2f", v)

        private fun nowTimeLabel(): String = SimpleDateFormat("HH:mm:ss", Locale.getDefault()).format(Date())
    }
}
