# AutoSRT 智能字幕

[![fnOS Native](https://img.shields.io/badge/fnOS-x86__64%20Native%20.fpk-1677FF)](https://github.com/fishand73/AutoSRT/releases)
[![ASR Engines](https://img.shields.io/badge/ASR-SenseVoiceSmall%20%7C%20faster--whisper-10B9D6)](#双-asr-引擎针对-intel-n100-深度优化)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](app/server/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E)](LICENSE)

专为 **Intel N100 飞牛 NAS（fnOS）** 打造的纯宿主机原生视频字幕生成与**两段式 AI 翻译**工具。  
无需 Docker、免手动配置端口，以标准 `.fpk` 安装至飞牛应用中心，支持后台实时监听影视目录、智能跳过已有中文字幕、本地离线语音识别、全局术语表一致翻译，最终原子落盘标准 `.zh.srt` 或双语 `.zh-en.srt`。

---

## 处理流水线

```mermaid
flowchart LR
    A["目录监听 / 扫描<br/>(watchdog + 写入防抖)"] --> B["ffprobe 探针<br/>(检测外挂/内封中字)"]
    B -->|已有中字| S["自动跳过"]
    B -->|待生成| C["ffmpeg 抽音<br/>(16kHz 单声道 WAV)"]
    C --> D["本地 ASR 引擎<br/>(SenseVoiceSmall / faster-whisper)"]
    D --> E["原文字幕 .orig.srt"]
    E --> F["Pass 1 全局建表<br/>(剧情梗概 + 角色/专词对照表)"]
    F --> G["Pass 2 并发分块翻译<br/>(50~80句/块 + 术语表 + 前5句上下文)"]
    G --> H["原子落盘<br/>.zh.srt / .zh-en.srt"]
```

---

## 核心特性

### 1. 飞牛 NAS 原生体验（免 Docker · 免端口 · 手机端适配）
- **飞牛统一网关集成**：通过 `${TRIM_APPDEST}/app.sock` Unix Socket 与 `/app/autosrt/` 路由通信，安装时**无需手动指定端口**，天然复用飞牛登录态、HTTPS 与 fnConnect 远程访问。
- **官方 `fnpack 1.3.4` 合规封装**：包含完整 `manifest`、最小权限 `config/privilege`、共享数据 `config/resource`、图形化安装/卸载向导以及全部 9 个 `cmd/*` 生命周期脚本；Python 虚拟环境隔离在 `${TRIM_PKGVAR}/venv`，不污染宿主机环境。
- **智能感知飞牛授权目录**：自动读取飞牛应用设置中的授权路径（包括个人文件子目录如 `/vol1/1000/Movies`），即使父目录无列举权限，WebUI 文件夹浏览器也能直达已授权目录。
- **零构建轻量化 WebUI（桌面 + 手机端响应式）**：桌面端类飞牛原生毛玻璃侧栏，移动端（`<= 768px`）自动切换底部导航栏、卡片化任务列表、全屏校对抽屉与底部弹窗，支持 iOS 安全区适配。

### 2. 后台异步监听 + 智能去重跳过
- `watchdog` 实时监听影视目录入库（Linux `inotify` + SMB/NFS 挂载轮询兜底），配合**文件写入稳定性防抖**（默认稳定 10 秒再入队），防止下载器或 SMB 传输未完成时误触发。
- `ffprobe` 自动检测：
  - 同目录已有 `.zh.srt` / `.ass` / `.chs` / `.zh-en.srt` 等中文外挂字幕（精确匹配主文件名，避免 `Ep1` 误撞 `Ep10`）；
  - 或视频内封了中文字幕轨（`chi` / `zho` / `zh` / 简中 / 繁中 / 双语）；
  - 满足任一条件即自动跳过，并记录跳过原因。
- 自动优选主音轨，避开导演解说 / 盲人解说音轨。

### 3. 双 ASR 引擎（针对 Intel N100 深度优化）
- **SenseVoiceSmall（默认主力，`sherpa-onnx` INT8 + Silero-VAD）**：非自回归端到端架构，在 Intel N100 4 核 CPU 上可达 **10x ~ 17x 实时速度**（100 分钟电影约 6–10 分钟识别完毕），严格按 512 采样窗口流式喂入 VAD 无时间轴漂移，峰值内存约 1GB。
- **faster-whisper（高精度备选，CTranslate2 INT8 + Silero-VAD）**：可在设置页一键切换，支持 `tiny` / `base` / `small` / `medium` / `large-v3-turbo`。
- **轻量声纹说话人分离（可选，`3D-Speaker CAM++` ONNX ~27MB）**：SenseVoice / Whisper 通用，纯 CPU 区分不同说话人（`S1` / `S2` / `S3`…），自动注入两段式 AI 翻译大幅提升多人对话人称与语气准确度，支持字幕不显示 / 换人 `- ` / `[角色名]` 三种展示风格。
- **三阶段解耦调度与低负载保护**：预抽音 / 本地 ASR / 云端翻译三条独立通道流水线并行，支持模型闲置自动卸载释放内存（默认 5 分钟）、Linux `nice` 低优先级调度与夜间空闲时段运行，不抢占飞牛影视 4K 播放资源。

### 4. 两段式 LLM 翻译（离线专属杀手锏）
- **Pass 1 全局建表**：压缩全片 `.orig.srt`，并自动读取同级 Emby / Jellyfin / 飞牛影视 `.nfo` 片名与演员表，一次性交给大模型提取 **剧情梗概 + 译风指导 + 角色名/地名/专有名词统一对照表**。
- **Pass 2 带表分块并发翻译**：按每 50–80 句一块并发调用 API，注入全局术语表 + **前 5 句历史上下文**，强制结构化 JSON 对齐时间轴序号；内置 `<think>` 思考标签剥离、容错解析与**漏句自动自愈补译**。
- **可视化人工微调与一键仅重译**：任务详情抽屉支持实时日志（SSE）、在线编辑全局名词表后一键「仅重译」（跳过 ASR 省时省算力）、双栏字幕对照微调并原子回写视频同级目录。
- **多 LLM Provider 池与自动故障转移（Auto-Failover）**：支持同时配置多个模型提供商（智谱 `GLM-4.7-Flash` 免费、魔搭 `ModelScope` 免费、`DeepSeek Flash`、`Gemini 4 Hydrogen`、硅基流动、OpenRouter、本地 Ollama 等），每个源独立保存 API Key、模型、并发数与思考开关；支持为 Pass 1 单独指定建表 Provider，并在主源触发限流（429/1302）、敏感拦截（1301）、额度耗尽或超时时按优先级自动切换备用源无缝续翻。

---

## 快速安装（飞牛 NAS）

### 方式一：直接下载 Release 安装包（推荐）

1. 前往 [Releases](https://github.com/fishand73/AutoSRT/releases) 下载最新 `autosrt-x.y.z-x86.fpk`。
2. 打开飞牛桌面 **「应用中心」 → 右上角「手动安装」**，上传 `.fpk` 完成安装。
3. **授予媒体目录读写权限（关键步骤）**：
   - 进入 **「应用中心」 → 「已安装」 → 「AutoSRT 智能字幕」 → 「应用设置」 → 「文件夹权限」**。
   - 添加需要自动生成字幕的影视目录（如个人文件下的子目录 `/vol1/1000/Movies`）并勾选 **读写权限**，保存后生效。
4. 点击飞牛桌面 **AutoSRT 智能字幕** 图标进入管理页：
   - **「引擎与模型」**：下载 `Silero VAD`（~3MB）与 `SenseVoiceSmall INT8`（~160MB），内置国内镜像加速。
   - **「监听与媒体库」**：一键勾选已授权的影视文件夹加入自动监听，也可体检全库并手动勾选入队。
   - **「系统设置 → 两段式 AI 翻译」**：选择免费或低成本预设，粘贴 API Key，点击 **「一键测试 LLM 连通性」** 并保存。

### 方式二：从源码打包 `.fpk`

脚本会自动查找或下载飞牛官方 `fnpack 1.3.4` 并完成规范化校验与打包：

- **Windows (PowerShell)**：
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\scripts\build_fpk.ps1
  ```
- **Linux / macOS / 飞牛 SSH**：
  ```bash
  bash ./scripts/build_fpk.sh
  ```

打包产物将输出到 `dist/autosrt-<version>-x86.fpk`。

---

## 推荐翻译模型（免费 & 超低成本）

| 方案 | 平台 | 推荐模型 | 特点与建议设置 |
| :--- | :--- | :--- | :--- |
| **国内免代理 · 批量扫库首选** | 智谱开放平台 | `glm-4.7-flash` | **免费**、200K 上下文、不限总量，分块 `50` / 并发 `1`（自动关闭思考） |
| **国内免代理 · 免费大杯模型** | 魔搭 ModelScope | `Qwen/Qwen3.5-27B` | 绑定阿里云实名享每日免费额度，分块 `50` / 并发 `2` |
| **国内免代理 · 极致性价比** | DeepSeek / 智谱付费 | `deepseek-flash` / `glm-5.3-flash` | 中文影视口语自然，一部 2 小时电影仅数分钱，并发 `4` |
| **NAS 有代理 · 翻译天花板** | Google AI Studio | `gemini-4-hydrogen` / `gemini-3.5-flash-lite` | 1M 上下文 + 原生严格 JSON Schema，Free Tier 并发设 `1~2` |

---

## Intel N100 推荐运行参数

| 配置项 | 推荐值 | 说明 |
| :--- | :--- | :--- |
| **本地 ASR 引擎** | `SenseVoiceSmall (INT8)` | 10x~17x 实时速度，100 分钟影片约 6–10 分钟识别完毕 |
| **CPU 推理线程数** | `3` 或 `4` | N100 为 4 核 4 线程，设为 `3` 可给飞牛影视/SMB 留出余量 |
| **模型闲置卸载** | `300` 秒 | 8GB 内存设备任务结束后自动释放 ~1GB RAM |
| **Linux Nice 优先级** | `10` | 降低后台抽音 CPU 抢占优先级 |
| **每块句数 / 上下文 / 并发** | `50~60` 句 / 前 `5` 句 / 并发 `2~4` | 免费接口建议并发 `2`，付费接口可设 `4~8` |

---

## 目录结构

```text
AutoSRT/
├── manifest                          # fnOS 应用清单
├── ICON.PNG / ICON_256.PNG           # 飞牛应用图标
├── config/
│   ├── privilege                     # 最小权限运行配置 (run-as: package)
│   └── resource                      # 共享数据目录声明 (autosrt)
├── wizard/
│   ├── install                       # 图形化安装向导（监听目录/ASR/LLM/国内镜像）
│   └── uninstall                     # 卸载向导（支持保留已下载模型）
├── cmd/
│   ├── main                          # start / stop / restart / status 守护进程脚本
│   ├── install_init / install_callback
│   ├── upgrade_init / upgrade_callback
│   ├── uninstall_init / uninstall_callback
│   └── config_init / config_callback # 自动同步飞牛授权目录快照
├── app/
│   ├── ui/config                     # 飞牛统一网关 iframe 入口配置
│   └── server/                       # FastAPI 后端 + 零构建原生前端 + 单元测试
│       ├── pyproject.toml
│       ├── requirements.txt
│       ├── tests/
│       └── autosrt/
│           ├── config.py             # 配置模型与 fnOS 运行时路径感知
│           ├── db.py                 # SQLite WAL 任务与实时日志持久化
│           ├── media/                # ffprobe 探针 / ffmpeg 抽音 / SRT 原子落盘
│           ├── asr/                  # SenseVoiceSmall / faster-whisper / 模型中心
│           ├── translator/           # 两段式 LLM 翻译管线与统一客户端
│           ├── watcher/              # watchdog 实时监听 / 防抖 / 媒体库扫描
│           ├── worker/               # 异步调度队列与 SSE 状态推送
│           └── web/                  # FastAPI 路由 + 桌面/移动响应式前端
└── scripts/
    ├── build_fpk.ps1                 # Windows PowerShell 一键打包（fnpack 1.3.4）
    ├── build_fpk.sh                  # Linux / macOS / fnOS 一键打包（fnpack 1.3.4）
    └── dev_run.sh                    # 本地开发调试启动脚本
```

---

## 本地开发与测试

```bash
# 1. 启动本地开发服务（自动创建虚拟环境并监听 http://127.0.0.1:18680）
bash ./scripts/dev_run.sh

# 2. 运行单元测试
cd app/server
pytest -v
```

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
