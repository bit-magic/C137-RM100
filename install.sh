# 1. 安装 ffmpeg 与基础工具
sudo apt update && sudo apt install -y ffmpeg bzip2 wget python3-pip python3-venv

# 2. 创建项目目录与虚拟环境
python3 -m venv venv
source venv/bin/activate

mkdir -p ./models && cd ./models
# 3. 安装 Python 依赖
pip install sherpa-onnx edge-tts numpy requests pywebpush

# 4. 下载本地 ASR 模型（Paraformer-zh int8）
wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-int8-2025-10-07.tar.bz2
tar -xvf sherpa-onnx-paraformer-zh-int8-2025-10-07.tar.bz2

# 5. （可选）下载本地降级 TTS 模型（MeloTTS 中英混读），不下载则仅用线上 Edge-TTS
wget https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-melo-tts-zh_en.tar.bz2
tar -xvf vits-melo-tts-zh_en.tar.bz2
