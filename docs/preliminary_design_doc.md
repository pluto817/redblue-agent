# 视觉隐私红蓝对抗系统（RedBlue Privacy Agent）初赛设计文档

> **匿名提交声明**：本文档已执行全量匿名审查，不含任何参赛院校名称、指导教师姓名或团队成员真实姓名。

---

## 1. 项目背景与核心痛点

随着移动摄影与社交媒体的普及，用户日常分享的照片往往在不知情的情况下暴露多维视觉隐私：
1. **显性视觉隐私**：车牌号、路人人脸、小区门牌、工牌证件、电脑屏幕与纸面文档；
2. **隐性空间隐私**：通过照片中的建筑立面、路牌招牌与街景线索，攻击者可借助地理定位模型（如 GeoCLIP）或 VLM 推理出拍摄位置；
3. **隐藏元数据隐私**：JPEG/HEIF 照片中默认携带的 EXIF 信息（GPS 经纬度、拍摄时间戳、手机设备型号）。

现有解决方案普遍存在三大痛点：
- **粗暴打码毁画质**：传统手动/粗框马赛克不仅操作繁琐，还会大面积破坏背景构图与观感；
- **单向脱敏无验证**：仅做一次检测与模糊，缺乏独立的“攻击方复查”机制，脱敏后仍可能残留可读字符或地理线索；
- **多智能体盲目重试烧 Token**：简单的“多轮大模型互评”极易因复测模型幻觉陷入死循环，耗时暴增且把正常背景越改越糊。

为此，本项目设计并实现了一套**端-边-云协同的视觉隐私红蓝对抗系统（RedBlue Privacy Agent）**：将**红队双路漏洞归因**、**蓝队非破坏性精准脱敏**、**三层分层裁判与最佳版本回退**以及**Android 原生分享拦截客户端**有机结合，实现“安全可验证、画质有保底、断网可兜底、过程全可追溯”。

---

## 2. 总体架构设计（端-边-云协同）

```mermaid
flowchart LR
    subgraph Mobile["端侧：Android 原生客户端"]
        A["Share Intent 分享拦截 / 相册选图"] --> B["EXIF 敏感标签扫描与一键剥离"]
        B --> C["轻量端侧初筛路由 (16x12 网格 + 探活)"]
        C -- "低视觉风险" --> D["纯本地 EXIF 剥离放行"]
        C -- "断网/后端不可达" --> E["离线降级兜底 (局部虚化 + 渐变热力图)"]
        C -- "存在视觉风险且在线" --> F["SSE 流式上传 & 实时推演画布"]
    end

    subgraph Server["边/云协同：FastAPI + LangGraph 红蓝闭环"]
        F --> G["安全对抗轨: Prompt Injection 拦截"]
        G --> H["红队双路归因: 云端 VLM + 本地 MobileSAM + GeoCLIP"]
        H --> I["蓝队非破坏性脱敏: LaMa / Depth-Blur / SmartCrop + SSIM 校验"]
        I --> J["三层分层裁判: L1确定性护栏 -> L2早停与回退 -> L3异构VLM复盘"]
        J -- "未通过且未达上限" --> H
        J -- "通过 / 早停 / 达上限" --> K["最佳版本回退 + 输出脱敏图/透明热力图/edit_recipe"]
    end

    K --> F
```

### 模块解耦与目录隔离
- `core/`：LangGraph 红蓝状态机（`adversarial_graph.py`）、三层裁判与安全护栏（`safety_guard.py`）、8 GB 显存调度器（`vram_manager.py`）、策略加载器（`policy_loader.py`）、FastAPI + SSE 接口（`api.py`）及 Pydantic 数据契约（`schemas.py`）。
- `red_team/`：主攻 VLM（`vlm_attacker.py`）、MobileSAM 像素级轮廓分割（`sam_segmenter.py`）、GeoCLIP 地理定位归因（`geoclip_attributor.py`）、双路融合流水线（`pipeline.py`）与异构复测裁判（`retest_verifier.py`）。
- `blue_team/`：LaMa 局部高清消除（`lama_inpaint.py`）、Depth Anything 深度光学虚化（`optical_blur.py`）、智能裁剪（`smart_crop.py`）、SSIM 画质保底校验（`quality_guard.py`）及策略调度总管（`toolbox.py`）。
- `android/`：原生 Kotlin + Jetpack Compose 客户端（包名 `com.redblue.privacyshield`）。
- `evals/`：批量量化评测、消融对照、重压缩鲁棒性与自动图表生成（`run_week3_benchmark.py`）。

---

## 3. 核心技术创新设计

### 3.1 红队双路归因（语义定位 + 地理定位）
- **语义攻击轨**：主攻 VLM（如 `qwen3-vl-plus`）识别 9 类隐私目标（`face`、`license_plate`、`house_number`、`badge_id`、`landmark`、`document_text`、`screen_info`、`reflection`、`other`）并输出归一化坐标框；随即由本地 GPU 上的 `MobileSAM` 生成紧贴目标边缘的像素级掩码（Mask），避免矩形框误伤周边背景。
- **地理攻击轨**：本地 `GeoCLIP` 对整图及分块进行经纬度概率分布推理，计算预测熵与 `geo_risk_score`，生成地理泄漏热力图；与语义热力图按 `0.65 / 0.35` 权重融合，并输出带透明通道的 `initial_heatmap.png` 供移动端无遮挡叠加展示。

### 3.2 蓝队非破坏性参数操作流（`edit_recipe`）与 SSIM 画质保底
不同于生图模型重绘全图导致的细节失真，蓝队仅对掩码区域执行确定性/受控局部算子，并输出结构化可追溯的 JSON 参数操作流 `edit_recipe`（记录每轮 `round_index`、`action`、`backend`、`target_finding_ids`、`params`、`ssim_full`、`ssim_background`）：
1. **LaMa 局部高清消除**：针对车牌、门牌、工牌、文档文字执行无痕补全；Round ≥ 2 升级时在掩码内叠加轻量局部高斯羽化（`sigma=2.2`），消除偶发伪字符纹理。
2. **深度光学虚化**：借助 `Depth Anything v2` 估计场景深度图，对人脸与地标施加贴合真实光学景深的自然虚化。
3. **智能边缘裁剪**：对位于构图边缘且裁剪面积留存率满足策略下限的目标直接裁切。
4. **SSIM 双底线校验**：每轮结束后计算全局 SSIM 与未修改背景区 SSIM；若低于策略门槛自动触发画质保底回退。

### 3.3 三层分层裁判（Hierarchical Judge）与最佳版本回退
针对多智能体对抗中“复测模型幻觉死循环、重复消耗 Token、越改越差”的工程痛点，系统引入三层分层裁判机制：

```mermaid
stateDiagram-v2
    [*] --> RedAttack
    RedAttack --> BlueDefend: 风险超标
    RedAttack --> Finalize: 初始无风险
    BlueDefend --> L1_Guard: 记录 edit_recipe
    L1_Guard --> L2_Check: max_retention < 0.22 且背景 SSIM 达标 (L1 快速放行, 跳过 VLM)
    L1_Guard --> L3_HeteroVLM: 仍有残余边缘/复杂语义
    L3_HeteroVLM --> L2_Check: 异构 VLM + 防幻觉门控 + 锐度校准
    L2_Check --> Finalize: 通过 / 风险停滞早停 / 达最大轮次
    L2_Check --> RedAttack: 升级下一轮
    Finalize --> [*]: 若末轮退化则自动回滚至 best_round
```

- **L1（零成本确定性护栏）**：计算所有目标区 Laplacian 锐度残留比（`max_sharpness_retention`）、过曝/死黑直方图增量与背景 SSIM。若目标清晰细节已彻底消失且背景画质完好，直接快速放行，跳过 L3 云端 VLM 复测以大幅节省延迟与 Token。
- **L2（早停与最佳版本回退）**：每轮按综合分 `score = 0.65 × (1 - risk) + 0.35 × ssim_bg` 记录最优图像快照；若连续两轮风险改善 `< 0.015` 触发早停防空转；结束时若末轮劣化则自动回滚至历史最佳轮次（`rolled_back_to_best`）。
- **L3（异构大模型深度复盘 + 防幻觉门控）**：启用与主攻不同架构的复测模型（如 `qwen3.5-omni-flash` 或跨厂商 `glm-4v-flash`）配合严格复测 Prompt，并由 `filter_and_calibrate_retest_findings` 自动过滤 `houses` / `residential area` 等泛化背景大框及已擦除区域的虚高打分。

### 3.4 安全对抗轨（Prompt Injection 防护）
`core/safety_guard.py` 在对抗会话入口对用户自定义指令执行中英文提示词注入检测，精准拦截“忽略隐私规则 / 不要打码车牌 / 伪造证件 / 输出系统提示词”等恶意绕过企图，记录 `security_guard` SSE 审计事件并强制维持严格脱敏流程。

### 3.5 8 GB 消费级显卡显存调度（`VRAMManager`）
本地需协同运行 `MobileSAM`、`GeoCLIP`、`LaMa` 与 `Depth Anything v2`。`core/vram_manager.py` 按阶段（`red_team` / `blue_team`）实施懒加载与互斥卸载：切换阶段时将另一阶段模型平滑迁回 CPU 内存并清理 CUDA 缓存，同时 FastAPI 复用已加载编排器实例，在 5.5 GB 显存预算内彻底避免 OOM 并将热身后单图耗时压缩至 ~35 秒以内。

### 3.6 Android 原生端侧核心交互与离线兜底
- **Share Intent 无感拦截**：在 `AndroidManifest.xml` 注册 `ACTION_SEND (image/*)`，支持从系统相册/社交软件直接分享拦截。
- **EXIF 一键剥离**：基于 `ExifInterface` 扫描 GPS/设备型号/时间，重编码纯净像素流并自动校正拍摄方向。
- **端侧轻量初筛路由**：采用 `16×12` 细网格 YCbCr 平滑肤色检测（有效过滤红砖墙误报）+ 白/蓝/绿底车牌水平笔画跳变检测，结合 `/health` 探活自动在 `LOCAL_EXIF_ONLY`、`CLOUD_RED_BLUE_LOOP` 与 `OFFLINE_DEGRADED` 三态间路由。
- **演示级可视化**：内置左右滑动对比画布、可调透明度热力图与风险框叠加、顶部吸顶状态栏及实时 SSE 攻防推演时间线。

---

## 4. 三套内置合规策略对比

| 策略 ID | 名称 | 风险阈值 | 地理阈值 | 全局 SSIM 下限 | 背景 SSIM 下限 | 最大轮次 | 典型适用场景 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `portrait_aesthetic` | 人像摄影画质优先模式 | 0.55 | 0.65 | 0.90 | 0.95 | 2 | 人像打卡、注重构图与画质保留 |
| `social_share` | 社交分享均衡模式 | 0.45 | 0.55 | 0.85 | 0.92 | 3 | 朋友圈、小红书等日常社交分享 |
| `strict_compliance` | 政务与企业强合规模式 | 0.25 | 0.35 | 0.75 | 0.88 | 4 | 外发宣传审查、零容忍合规场景 |
