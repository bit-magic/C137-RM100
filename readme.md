# C137-RM100

> A hundred years of adventures — an open-source robot powered by ESP32-S3 & local AI.
> 100 年大冒险 —— 基于 ESP32-S3 与本地 AI 的开源机器人。

![C137-RM100](./web/icon.svg)

## Quick Start / 快速开始

Before running **C137-RM100**, please complete the following prerequisites for full local voice interaction and tool-calling capabilities.  
使用 **C137-RM100** 前，请先完成以下前置步骤，以获得完整的本地语音交互与工具调用体验。

### 1. Install `herdr` / 安装 `herdr`

C137-RM100 integrates with `herdr` to bridge terminal sessions and tool calling, enabling smoother voice-driven control. Make sure the `herdr` command is available in your `PATH`.  
C137-RM100 通过 `herdr` 桥接终端会话与工具调用能力，安装后可直接使用语音控制工作流。请确保命令行中可直接执行 `herdr`。

### 2. Install Local ASR / TTS Modules / 安装本地 ASR / TTS 模块

Run the installation script from the repository root to set up local speech recognition (`Paraformer-zh`) and text-to-speech (`MeloTTS`) dependencies and models:  
在项目根目录下运行安装脚本，自动配置本地语音识别（`Paraformer-zh`）与语音合成（`MeloTTS`）依赖及模型：

```bash
chmod +x install.sh
./install.sh
```

> Note / 提示：`install.sh` contains `sudo apt` and interactive `venv` setup steps; if your environment already has `venv` and `models/`, make sure `sherpa-onnx`, `edge-tts`, `numpy`, and `requests` are installed inside `./venv`.

### 3. Configure `.env` / 配置环境变量

Copy either the minimal template (`.env.min.example`) or the full template (`.env.full.example`) to `.env` and fill in your OpenAI-compatible `LLM_API_KEY`:  
复制最简示例（`.env.min.example`）或完整示例（`.env.full.example`）为 `.env`，并填入你的 OpenAI 兼容接口密钥（`LLM_API_KEY`）：

```bash
cp .env.min.example .env
# Or copy full options / 或复制完整配置示例：
# cp .env.full.example .env
```

- Minimal required fields in `.env.min.example`: `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`.
- If running locally without `herdr`, set `HERDR_ENABLED=false` in `.env` (or inspect `.env.full.example` for `HOST`, `PORT`, `TTS_PRIMARY`, `SSL_CERT`, `SSL_KEY`, and `HERDR_*` options).

### 4. Start the Server / 启动服务

Activate the virtual environment (or call `./venv/bin/python` directly) and launch `server.py` (compatible alias `tts_server.py` also works):  
激活虚拟环境（或直接使用 `./venv/bin/python`）并启动服务端（兼容旧命令 `python tts_server.py`）：

```bash
source venv/bin/activate
python server.py
```

By default, the server listens on `http://0.0.0.0:8080` (`HOST=0.0.0.0`, `PORT=8080`).  
默认监听 `http://0.0.0.0:8080`（可通过 `.env` 中的 `HOST` / `PORT` 修改）。

### 5. Open Web Console & Mobile PWA / 访问网页端与移动端 PWA

- **Simple Mode (Default) / 极简交互模式（默认）**: `http://127.0.0.1:8080/` or `http://127.0.0.1:8080/?mode=simple`
- **Debug Console / 调试台模式**: `http://127.0.0.1:8080/?mode=debug`
- **HTTPS & iOS Safari Mic / PWA**: Browsers on LAN / iOS Safari require a trusted HTTPS context (`https://<LAN-IP>:8080/`) to enable microphone recording (`getUserMedia`) and PWA installation. Configure `SSL_CERT` and `SSL_KEY` in `.env` to start the server in `https` mode automatically.  
  局域网手机或 iOS Safari 使用网页麦克风与 PWA「添加到主屏幕」时，需在 `.env` 中配置受信任证书的 `SSL_CERT` 与 `SSL_KEY` 路径，服务端会自动以 `https://` 启动。
