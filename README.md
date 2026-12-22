# 视觉隐私红蓝对抗系统（RedBlue Privacy Agent）

面向社交分享与合规审查场景的**端-边-云协同视觉隐私保护系统**：通过「红队双路漏洞归因 → 蓝队非破坏性精准脱敏 → 三层分层裁判与异构复测」闭环，在尽可能保全原图画质（背景 SSIM > 0.99）的前提下自动消除车牌、人脸、门牌、证件文字与地理定位泄漏风险。

## 核心架构

- **红队双路归因（`red_team/`）**：视觉大模型（VLM）原生框选 + `MobileSAM` 像素级精准轮廓分割 + `GeoCLIP` 地理定位风险热力图。
- **蓝队精准脱敏工具箱（`blue_team/`）**：`LaMa` 局部高清消除、`Depth Anything` 深度光学虚化、智能裁剪三大算子，配套 `SSIM` 画质保底校验与 Round 2+ 渐进升级。
- **LangGraph 红蓝闭环与三层分层裁判（`core/`）**：
  - **L1 零成本确定性护栏**：背景 SSIM、过曝/死黑直方图增量、目标区 Laplacian 锐度残留比（可跳过冗余 VLM 复测调用）；
  - **L2 早停与最佳版本回退**：防空转烧 Token，保留非破坏性参数操作流（`edit_recipe`）与最优轮次自动回滚；
  - **L3 异构大模型深度复盘**：严格复测 Prompt + 泛化背景大框防幻觉门控；
  - **安全对抗轨**：内置中英文提示词注入（Prompt Injection）检测与拦截。
- **Android 原生客户端（`android/`）**：Kotlin + Jetpack Compose 实现系统相册 `Share Intent` 分享拦截、EXIF 一键剥离、端侧轻量初筛路由、断网离线降级兜底、脱敏前后滑动对比画布、隐私热力图叠加与 SSE 实时攻防推演面板。
- **自动化量化测评（`evals/`）**：内置 4 组架构消融对照、3 套合规策略权衡、社交平台重压缩鲁棒性与安全注入测试，详见 [week3_benchmark_report.md](evals/week3_benchmark_report.md)。
- **初赛完整文档（`docs/`）**：
  - [初赛设计文档](docs/preliminary_design_doc.md)
  - [Beta 版测试报告](docs/beta_test_report.md)
  - [AI 辅助编程记录](docs/ai_assisted_dev_log.md)
  - [真机攻防演示视频录制脚本](docs/demo_video_script.md)

## 快速启动

### 1. 后端服务（FastAPI + SSE）
```powershell
copy .env.example .env
# 在 .env 中填入你的 VLM API Key（.env 已被 .gitignore 忽略，切勿提交密钥）
.\.venv\Scripts\python.exe -m uvicorn core.api:app --host 0.0.0.0 --port 8000
```

### 2. 运行自动化测试与第 3 周量化测评
```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe evals/run_week3_benchmark.py --limit 20
```

### 3. Android 真机联调
详见 [android/README.md](android/README.md)。
