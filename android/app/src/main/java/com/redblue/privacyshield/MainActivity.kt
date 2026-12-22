package com.redblue.privacyshield

import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CleaningServices
import androidx.compose.material.icons.filled.CloudQueue
import androidx.compose.material.icons.filled.Image
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.Shield
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.FileProvider
import com.redblue.privacyshield.ui.BeforeAfterCanvas
import com.redblue.privacyshield.ui.MainUiState
import com.redblue.privacyshield.ui.MainViewModel
import com.redblue.privacyshield.ui.SummaryMetricsBar
import com.redblue.privacyshield.ui.TraceTimelinePanel
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity() {

    private val viewModel: MainViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        handleIncomingIntent(intent)

        setContent {
            val state by viewModel.uiState.collectAsState()
            MaterialTheme(
                colorScheme = darkColorScheme(
                    primary = Color(0xFF38BDF8),
                    secondary = Color(0xFFFF4D6D),
                    background = Color(0xFF0B1020),
                    surface = Color(0xFF111827),
                    onBackground = Color(0xFFF8FAFC),
                    onSurface = Color(0xFFF8FAFC),
                )
            ) {
                PrivacyShieldScreen(
                    state = state,
                    onPickImage = { uri -> viewModel.loadImageFromUri(uri, fromShareIntent = false) },
                    onLoadDemo = { viewModel.loadDemoImage() },
                    onSelectPolicy = { viewModel.selectPolicy(it) },
                    onStripExif = { viewModel.stripExifOnly() },
                    onStartProtection = { forceCloud -> viewModel.startProtection(forceCloud) },
                    onToggleHeatmap = { viewModel.toggleHeatmap() },
                    onHeatmapAlpha = { viewModel.setHeatmapAlpha(it) },
                    onToggleBoxes = { viewModel.toggleBoxes() },
                    onSaveConfig = { url, mock, offline -> viewModel.updateBackendConfig(url, mock, offline) },
                    onRefreshHealth = { viewModel.refreshBackendStatus() },
                    onExportAndShare = { exportAndShareImage() },
                )
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleIncomingIntent(intent)
    }

    private fun handleIncomingIntent(intent: Intent?) {
        if (intent?.action == Intent.ACTION_SEND && intent.type?.startsWith("image/") == true) {
            val sharedUri: Uri? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
            } else {
                @Suppress("DEPRECATION")
                intent.getParcelableExtra(Intent.EXTRA_STREAM)
            }
            if (sharedUri != null) {
                viewModel.loadImageFromUri(sharedUri, fromShareIntent = true)
            }
        }
    }

    private suspend fun exportAndShareImage() {
        val file = viewModel.exportSanitizedFile() ?: return
        val contentUri = FileProvider.getUriForFile(
            this,
            "${packageName}.fileprovider",
            file,
        )
        val shareIntent = Intent(Intent.ACTION_SEND).apply {
            type = "image/jpeg"
            putExtra(Intent.EXTRA_STREAM, contentUri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivity(Intent.createChooser(shareIntent, "安全分享已脱敏图片"))
    }
}

@Composable
private fun PrivacyShieldScreen(
    state: MainUiState,
    onPickImage: (Uri) -> Unit,
    onLoadDemo: () -> Unit,
    onSelectPolicy: (String) -> Unit,
    onStripExif: () -> Unit,
    onStartProtection: (Boolean) -> Unit,
    onToggleHeatmap: () -> Unit,
    onHeatmapAlpha: (Float) -> Unit,
    onToggleBoxes: () -> Unit,
    onSaveConfig: (String, Boolean, Boolean) -> Unit,
    onRefreshHealth: () -> Unit,
    onExportAndShare: suspend () -> Unit,
) {
    var showSettingsDialog by remember { mutableStateOf(false) }
    val scope = rememberCoroutineScope()
    val imagePicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetContent()
    ) { uri ->
        if (uri != null) onPickImage(uri)
    }

    Scaffold(
        containerColor = Color(0xFF0B1020),
        topBar = {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(Color(0xFF0B1020))
                    .statusBarsPadding()
                    .padding(horizontal = 14.dp, vertical = 10.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(
                        contentAlignment = Alignment.Center,
                        modifier = Modifier
                            .size(36.dp)
                            .clip(RoundedCornerShape(10.dp))
                            .background(Color(0xFF172554)),
                    ) {
                        Icon(
                            imageVector = Icons.Default.Shield,
                            contentDescription = null,
                            tint = Color(0xFF38BDF8),
                            modifier = Modifier.size(22.dp),
                        )
                    }
                    Spacer(modifier = Modifier.width(10.dp))
                    Column {
                        Text(
                            text = "净影随行",
                            color = Color.White,
                            fontSize = 17.sp,
                            fontWeight = FontWeight.Bold,
                        )
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Box(
                                modifier = Modifier
                                    .size(7.dp)
                                    .clip(CircleShape)
                                    .background(
                                        when {
                                            state.forceOffline -> Color(0xFFFB923C)
                                            state.backendOnline -> Color(0xFF22C55E)
                                            else -> Color(0xFFEF4444)
                                        }
                                    ),
                            )
                            Spacer(modifier = Modifier.width(6.dp))
                            Text(
                                text = if (state.forceOffline) "离线降级模式" else state.backendStatusText,
                                color = Color(0xFF94A3B8),
                                fontSize = 11.sp,
                            )
                        }
                    }
                }
                IconButton(onClick = { showSettingsDialog = true }) {
                    Icon(
                        imageVector = Icons.Default.Settings,
                        contentDescription = "后端与模式配置",
                        tint = Color(0xFFCBD5E1),
                    )
                }
            }
        },
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .navigationBarsPadding()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 14.dp, vertical = 6.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {

            // Source picker row
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                OutlinedButton(
                    onClick = { imagePicker.launch("image/*") },
                    modifier = Modifier.weight(1f),
                ) {
                    Icon(Icons.Default.Image, contentDescription = null, modifier = Modifier.size(16.dp))
                    Spacer(modifier = Modifier.width(6.dp))
                    Text("相册选图", fontSize = 13.sp)
                }
                OutlinedButton(
                    onClick = onLoadDemo,
                    modifier = Modifier.weight(1f),
                ) {
                    Icon(Icons.Default.CloudQueue, contentDescription = null, modifier = Modifier.size(16.dp))
                    Spacer(modifier = Modifier.width(6.dp))
                    Text("内置演示图", fontSize = 13.sp)
                }
            }

            // Policy selector chips
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                state.policies.forEach { policy ->
                    FilterChip(
                        selected = policy.policyId == state.selectedPolicyId,
                        onClick = { onSelectPolicy(policy.policyId) },
                        label = { Text(policy.name, fontSize = 12.sp) },
                    )
                }
            }

            // Status banner if active
            if (!state.statusBanner.isNullOrBlank()) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(10.dp))
                        .background(Color(0xFF172554))
                        .padding(horizontal = 12.dp, vertical = 8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    if (state.isRunning) {
                        CircularProgressIndicator(
                            modifier = Modifier.size(16.dp),
                            strokeWidth = 2.dp,
                            color = Color(0xFF38BDF8),
                        )
                        Spacer(modifier = Modifier.width(10.dp))
                    }
                    Text(
                        text = state.statusBanner,
                        color = Color(0xFFE0F2FE),
                        fontSize = 12.sp,
                    )
                }
            }

            // Visual Canvas (Before/After + Heatmap + BBoxes)
            if (state.originalBitmap != null) {
                BeforeAfterCanvas(
                    originalBitmap = state.originalBitmap,
                    sanitizedBitmap = state.sanitizedBitmap,
                    heatmapBitmap = state.heatmapBitmap,
                    findings = state.findings,
                    showHeatmap = state.showHeatmap,
                    heatmapAlpha = state.heatmapAlpha,
                    showBoxes = state.showBoxes,
                    onToggleHeatmap = onToggleHeatmap,
                    onHeatmapAlphaChange = onHeatmapAlpha,
                    onToggleBoxes = onToggleBoxes,
                )

                // EXIF status strip + one-click strip
                state.exifReport?.let { exif ->
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(12.dp))
                            .background(Color(0xFF131C31))
                            .border(
                                1.dp,
                                if (exif.hasSensitiveExif) Color(0x66F59E0B) else Color(0x6622C55E),
                                RoundedCornerShape(12.dp),
                            )
                            .padding(horizontal = 12.dp, vertical = 8.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = when {
                                    exif.stripped -> "EXIF 已纯净剥离"
                                    exif.hasSensitiveExif -> "发现 ${exif.findings.size} 项敏感 EXIF${if (exif.hasGps) " (含 GPS)" else ""}"
                                    else -> "未检出敏感 EXIF"
                                },
                                color = if (exif.hasSensitiveExif) Color(0xFFFBBF24) else Color(0xFF4ADE80),
                                fontSize = 12.sp,
                                fontWeight = FontWeight.SemiBold,
                            )
                            if (exif.gpsSummary != null) {
                                Text(
                                    text = "位置坐标：${exif.gpsSummary}",
                                    color = Color(0xFF94A3B8),
                                    fontSize = 11.sp,
                                )
                            }
                        }
                        TextButton(
                            onClick = onStripExif,
                            enabled = !state.isRunning,
                        ) {
                            Icon(Icons.Default.CleaningServices, contentDescription = null, modifier = Modifier.size(15.dp))
                            Spacer(modifier = Modifier.width(4.dp))
                            Text("一键剥离", fontSize = 12.sp)
                        }
                    }
                }

                // Action buttons
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Button(
                        onClick = { onStartProtection(false) },
                        enabled = !state.isRunning,
                        colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF0284C7)),
                        modifier = Modifier.weight(1.3f),
                    ) {
                        Icon(Icons.Default.PlayArrow, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(modifier = Modifier.width(4.dp))
                        Text("启动红蓝对抗", fontSize = 13.sp, fontWeight = FontWeight.Bold)
                    }
                    Button(
                        onClick = { scope.launch { onExportAndShare() } },
                        enabled = !state.isRunning && state.sanitizedBitmap != null,
                        colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF16A34A)),
                        modifier = Modifier.weight(1f),
                    ) {
                        Icon(Icons.Default.Share, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(modifier = Modifier.width(4.dp))
                        Text("安全分享", fontSize = 13.sp)
                    }
                }
            } else {
                // Empty state onboarding card
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(16.dp))
                        .background(Color(0xFF131C31))
                        .border(1.dp, Color(0xFF1E293B), RoundedCornerShape(16.dp))
                        .padding(20.dp),
                    horizontalAlignment = Alignment.CenterHorizontally,
                ) {
                    Icon(
                        imageVector = Icons.Default.Shield,
                        contentDescription = null,
                        tint = Color(0xFF38BDF8),
                        modifier = Modifier.size(44.dp),
                    )
                    Spacer(modifier = Modifier.height(10.dp))
                    Text(
                        text = "旅拍相册拦截 · 红蓝无痕净图与安心分享",
                        color = Color.White,
                        fontSize = 15.sp,
                        fontWeight = FontWeight.Bold,
                    )
                    Spacer(modifier = Modifier.height(6.dp))
                    Text(
                        text = "在旅行、探店或校园活动后，从系统相册点“分享”选择“净影随行 · 安心分享”，自动完成 EXIF 剥离、端侧初筛与红蓝无痕净图，保留氛围画质并附带 AI 改编透明说明。",
                        color = Color(0xFF94A3B8),
                        fontSize = 12.sp,
                        lineHeight = 18.sp,
                    )
                }
            }

            // Adversarial summary metrics
            state.summary?.let { summary ->
                SummaryMetricsBar(summary = summary)
            }

            // SSE live trace timeline
            TraceTimelinePanel(
                events = state.traceEvents,
                isRunning = state.isRunning,
            )

            Spacer(modifier = Modifier.height(16.dp))
        }
    }

    if (showSettingsDialog) {
        BackendSettingsDialog(
            currentUrl = state.backendUrl,
            currentMock = state.useMockVlm,
            currentOffline = state.forceOffline,
            statusText = state.backendStatusText,
            onDismiss = { showSettingsDialog = false },
            onTest = onRefreshHealth,
            onSave = { url, mock, offline ->
                onSaveConfig(url, mock, offline)
                showSettingsDialog = false
            },
        )
    }
}

@Composable
private fun BackendSettingsDialog(
    currentUrl: String,
    currentMock: Boolean,
    currentOffline: Boolean,
    statusText: String,
    onDismiss: () -> Unit,
    onTest: () -> Unit,
    onSave: (String, Boolean, Boolean) -> Unit,
) {
    var urlInput by remember { mutableStateOf(currentUrl) }
    var mockChecked by remember { mutableStateOf(currentMock) }
    var offlineChecked by remember { mutableStateOf(currentOffline) }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("后端与联调配置") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                OutlinedTextField(
                    value = urlInput,
                    onValueChange = { urlInput = it },
                    label = { Text("FastAPI 后端地址") },
                    placeholder = { Text("http://192.168.1.100:8000") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth(),
                )
                Text(
                    text = "提示：USB 联调可用 adb reverse tcp:8000 tcp:8000 配合 http://127.0.0.1:8000；同局域网 Wi-Fi 请填写电脑内网 IP。当前状态：$statusText",
                    color = Color(0xFF94A3B8),
                    fontSize = 11.sp,
                    lineHeight = 15.sp,
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text("后端快速演示 (Mock VLM)", fontSize = 13.sp)
                    Switch(checked = mockChecked, onCheckedChange = { mockChecked = it })
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text("强制离线降级兜底", fontSize = 13.sp)
                    Switch(checked = offlineChecked, onCheckedChange = { offlineChecked = it })
                }
            }
        },
        confirmButton = {
            Button(onClick = { onSave(urlInput, mockChecked, offlineChecked) }) {
                Text("保存并检测")
            }
        },
        dismissButton = {
            Row {
                TextButton(onClick = onTest) { Text("测速") }
                TextButton(onClick = onDismiss) { Text("取消") }
            }
        },
    )
}
