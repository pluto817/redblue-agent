# 《净影随行》——基于红蓝对抗的移动影像无痕净化与安心短片创作助手

> 面向 **《AI + 影像——移动摄影记录生活，随身剪辑辅助创作》** 赛题：聚焦大学生旅行出游、城市漫游、美食探店与校园日常的「素材净化 → 叙事成片 → 安心分享与权益透明披露」完整闭环。

## 核心亮点

- **红队双路归因（`red_team/`）**：旗舰视觉大模型（VLM）原生框选 + 本地 `MobileSAM` 像素级精准轮廓分割 + `GeoCLIP` 地理定位风险热力图。
- **蓝队非破坏性无痕净图（`blue_team/`）**：`LaMa` 局部高清消除、`Depth Anything v2` 深度光学虚化、智能裁剪三大算子 + `SSIM` 画质双底线校验（背景 SSIM 达 `0.9996`）。
- **安心旅拍短片一键成片（`blue_team/vlog_composer.py`）**：将净化后的多张生活照片与个人创作主题一键合成为带 **Ken Burns 推拉运镜、AI 旅途分镜字幕与片尾「AI 改编与隐私净化透明声明」** 的 MP4 短片（`POST /api/v1/vlog/compose`）。
- **三层分层裁判与安全对抗轨（`core/`）**：
  - `L1` 零成本确定性护栏（实测跳过 95% 冗余 VLM 复测，节省 73.8% Token 成本）；
  - `L2` 停滞早停 + 最佳版本回退（`rolled_back_to_best`）+ 非破坏性 `edit_recipe` 操作流；
  - `L3` 异构大模型深度复盘 + 防幻觉门控；
  - 安全对抗轨：中英文 Prompt Injection 恶意绕过指令 **100%** 拦截、**0%** 误报。
- **Android 原生客户端（`android/`）**：Kotlin + Jetpack Compose 实现系统相册 `Share Intent` 分享拦截、EXIF 一键剥离、16×12 细网格端侧初筛路由、断网离线降级兜底、滑动对比画布、透明热力图叠加与 SSE 实时攻防推演面板。
- **全套量化测评与参赛文档（`evals/`、`docs/`）**：
  - [项目计划书与系统设计说明书](docs/preliminary_design_doc.md)（含竞品对比、开源与原创边界声明）
  - [Beta 版量化测评实验报告](evals/week3_benchmark_report.md)（4 组消融 + 3 套策略 + 重压缩 + 注入拦截 + 全真实测）
  - [Beta 版测试报告](docs/beta_test_report.md)
  - [AI 辅助编程与工程演进记录](docs/ai_assisted_dev_log.md)
  - [4 分钟高清真机演示视频录制脚本](docs/demo_video_script.md)

## 快速启动

### 1. 启动后端（FastAPI + SSE + Vlog 成片）
```powershell
copy .env.example .env
# 在 .env 中填入你的 VLM API Key（.env 已被 .gitignore 忽略，切勿提交密钥）
.\.venv\Scripts\python.exe -m uvicorn core.api:app --host 0.0.0.0 --port 8000
```

### 2. 运行全量单元测试与量化测评
```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe evals/run_week3_benchmark.py --limit 20
```

### 3. Android 真机联调
详见 [android/README.md](android/README.md)。
