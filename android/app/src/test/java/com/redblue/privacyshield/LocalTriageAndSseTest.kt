package com.redblue.privacyshield

import com.redblue.privacyshield.model.RouteDecision
import com.redblue.privacyshield.model.TraceStage
import com.redblue.privacyshield.network.RedBlueApiClient
import com.redblue.privacyshield.privacy.LocalTriageRouter
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class LocalTriageAndSseTest {

    @Test
    fun routeDecision_prefersLocalExifOnlyForLowVisualRisk() {
        val route = LocalTriageRouter.decideRoute(
            visualRiskScore = 0.15f,
            hasSensitiveExif = true,
            backendReachable = true,
        )
        assertEquals(RouteDecision.LOCAL_EXIF_ONLY, route)
    }

    @Test
    fun routeDecision_usesCloudLoopWhenRiskyAndOnline() {
        val route = LocalTriageRouter.decideRoute(
            visualRiskScore = 0.72f,
            hasSensitiveExif = false,
            backendReachable = true,
        )
        assertEquals(RouteDecision.CLOUD_RED_BLUE_LOOP, route)
    }

    @Test
    fun routeDecision_degradesOfflineWhenBackendUnreachable() {
        val route = LocalTriageRouter.decideRoute(
            visualRiskScore = 0.72f,
            hasSensitiveExif = true,
            backendReachable = false,
        )
        assertEquals(RouteDecision.OFFLINE_DEGRADED, route)
    }

    @Test
    fun scorePixelsGrid_detectsSkinToneAndHighEdgeCandidates() {
        val w = 64
        val h = 64
        val pixels = IntArray(w * h) { (0xFF shl 24) or (40 shl 16) or (50 shl 8) or 60 }
        // Inject a skin-tone block in top-left cell
        val skinArgb = (0xFF shl 24) or (215 shl 16) or (155 shl 8) or 120
        for (y in 0 until 16) {
            for (x in 0 until 16) {
                pixels[y * w + x] = skinArgb
            }
        }
        val (score, boxes) = LocalTriageRouter.scorePixelsGrid(pixels, w, h)
        assertTrue("Expected elevated risk score, got $score", score >= 0.45f)
        assertTrue("Expected at least one candidate box", boxes.isNotEmpty())
        assertEquals("face", boxes.first().category)
    }

    @Test
    fun scorePixelsGrid_detectsWhitePlateAndRejectsBrickWall() {
        val w = 160
        val h = 120
        val pixels = IntArray(w * h) { (0xFF shl 24) or (70 shl 16) or (75 shl 8) or 80 }
        // Inject a high-texture red brick patch (alternating dark brick & mortar) -> should NOT be flagged as face
        for (y in 0 until 40) {
            for (x in 0 until 50) {
                val isMortar = (y % 4 == 0) || (x % 6 == 0)
                pixels[y * w + x] = if (isMortar) {
                    (0xFF shl 24) or (165 shl 16) or (155 shl 8) or 145
                } else {
                    (0xFF shl 24) or (145 shl 16) or (72 shl 8) or 58
                }
            }
        }
        // Inject a white license plate strip with dark vertical character bars
        for (y in 60 until 80) {
            for (x in 40 until 100) {
                val isCharBar = ((x - 40) % 4) < 2 && y in 64..76
                pixels[y * w + x] = if (isCharBar) {
                    (0xFF shl 24) or (20 shl 16) or (20 shl 8) or 25
                } else {
                    (0xFF shl 24) or (230 shl 16) or (232 shl 8) or 235
                }
            }
        }
        val (_, boxes) = LocalTriageRouter.scorePixelsGrid(pixels, w, h)
        assertTrue("Expected license_plate candidate", boxes.any { it.category == "license_plate" })
        assertTrue("Brick wall should not be flagged as face", boxes.none { it.category == "face" })
    }

    @Test
    fun parseSseEvent_parsesRedAttackAndResultArtifacts() {
        val redPayload = RedBlueApiClient.parseSseEvent(
            eventType = "red_attack",
            jsonData = """
                {
                  "round_index": 1,
                  "overall_risk_score": 0.82,
                  "risk_level": "high",
                  "geo_risk_score": 0.61,
                  "findings_count": 1,
                  "findings": [
                    {
                      "finding_id": "f1",
                      "category": "license_plate",
                      "label": "blue_plate",
                      "risk_score": 0.91,
                      "bbox": {"x1": 0.2, "y1": 0.5, "x2": 0.5, "y2": 0.7}
                    }
                  ]
                }
            """.trimIndent(),
            eventId = 2L,
            timestampLabel = "12:00:01",
            baseUrl = "http://127.0.0.1:8000",
        )
        assertEquals(TraceStage.RED_ATTACK, redPayload.traceEvent.stage)
        assertEquals(1, redPayload.findings.size)
        assertEquals("license_plate", redPayload.findings.first().category)

        val resultPayload = RedBlueApiClient.parseSseEvent(
            eventType = "result",
            jsonData = """
                {
                  "session_id": "abc123",
                  "policy_id": "social_share",
                  "status": "passed",
                  "total_rounds": 1,
                  "initial_risk_score": 0.82,
                  "final_risk_score": 0.21,
                  "risk_reduction": 0.61,
                  "retest_passed": true,
                  "total_latency_ms": 1240.5,
                  "final_quality": {"ssim_full": 0.94, "ssim_background": 0.98},
                  "artifacts": {
                    "final_sanitized": "/api/v1/sessions/abc123/artifacts/final_sanitized.png",
                    "initial_heatmap": "/api/v1/sessions/abc123/artifacts/initial_heatmap.png"
                  }
                }
            """.trimIndent(),
            eventId = 8L,
            timestampLabel = "12:00:05",
            baseUrl = "http://127.0.0.1:8000",
        )
        val summary = resultPayload.summary
        assertNotNull(summary)
        assertEquals("abc123", summary!!.sessionId)
        assertEquals(true, summary.retestPassed)
        assertEquals(
            "http://127.0.0.1:8000/api/v1/sessions/abc123/artifacts/final_sanitized.png",
            summary.sanitizedArtifactUrl,
        )
        assertEquals(
            "http://127.0.0.1:8000/api/v1/sessions/abc123/artifacts/initial_heatmap.png",
            summary.initialHeatmapArtifactUrl,
        )
    }
}
