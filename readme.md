# C137-RM100

> A hundred years of adventures — an open-source robot powered by ESP32-S3 & local AI.
> 100 年大冒险 —— 基于 ESP32-S3 与本地 AI 的开源机器人。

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
