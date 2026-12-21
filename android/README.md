# 视觉隐私红蓝护盾 · Android 原生客户端 (Beta)

## 核心能力
1. **Share Intent 分享拦截**：在系统相册或社交 App 点击“分享” -> 选择 **隐私脱敏后分享**，自动拦截图片并启动脱敏流程。
2. **EXIF 一键剥离**：端侧本地检测 GPS 坐标、设备型号、拍摄时间等敏感 EXIF 标签，支持一键重编码纯净剥离并二次校验。
3. **轻量端侧初筛与智能路由**：毫秒级本地检测人像肤色与高频文本/车牌候选区，结合后端 `/health` 探活自动路由：
   - `LOCAL_EXIF_ONLY`：低视觉风险时零延迟本地剥离 EXIF；
   - `CLOUD_RED_BLUE_LOOP`：存在视觉风险且后端在线时，流式接入云端 LangGraph 红蓝对抗与异构复测闭环；
   - `OFFLINE_DEGRADED`：断网或后端不可达时无缝降级至端侧局部虚化 + 本地热力图兜底。
4. **演示级可视化面板**：
   - 脱敏前后左右滑动对比画布；
   - 红队隐私热力图透明度叠加 + 风险边界框开关；
   - SSE Trace 实时攻防推演时间线与 SSIM/风险降幅指标卡。

## 真机与后端联调

### 1. 启动本地 FastAPI 后端
在项目根目录运行：
```powershell
.\.venv\Scripts\python.exe -m uvicorn core.api:app --host 0.0.0.0 --port 8000
```

### 2. 连接方式（二选一）
- **USB 线直连（推荐，最稳定）**：
  ```powershell
  D:\Android\Sdk\platform-tools\adb.exe reverse tcp:8000 tcp:8000
  ```
  App 右上角设置保持默认 `http://127.0.0.1:8000` 即可。
- **同一局域网 Wi-Fi**：
  在电脑运行 `ipconfig` 获取局域网 IPv4（如 `192.168.1.100`），在 App 右上角设置改为 `http://192.168.1.100:8000`。

### 3. 本地编译 Debug APK
```powershell
$env:JAVA_HOME = "D:\IDEA\IntelliJ IDEA 2025.2.1\jbr"
$env:ANDROID_HOME = "D:\Android\Sdk"
cd android
D:\Android\gradle-8.11.1\bin\gradle.bat testDebugUnitTest assembleDebug
```
编译产物位于 `android/app/build/outputs/apk/debug/app-debug.apk`。
