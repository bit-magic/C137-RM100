"""本地 ASR (Paraformer-zh) 与双引擎 TTS (MeloTTS / Edge-TTS) 语音处理模块。"""

import asyncio
import io
import os
import re
import subprocess
import threading
import wave

import numpy as np
import sherpa_onnx

try:
    import edge_tts
except ImportError:
    edge_tts = None

from core import ROOT_DIR

DEFAULT_VOICE = os.getenv("DEFAULT_VOICE", "zh-CN-XiaoxiaoNeural")
TTS_PRIMARY = os.getenv("TTS_PRIMARY", "melo").lower()

ASR_MODEL_DIR = os.path.join(ROOT_DIR, "models/sherpa-onnx-paraformer-zh-int8-2025-10-07")
PARAFORMER_MODEL = os.path.join(ASR_MODEL_DIR, "model.int8.onnx")
PARAFORMER_TOKENS = os.path.join(ASR_MODEL_DIR, "tokens.txt")
ASR_CPU_THREADS = int(os.getenv("ASR_CPU_THREADS", "4"))

TTS_MODEL_DIR = os.path.join(ROOT_DIR, "models/vits-melo-tts-zh_en")
TTS_CPU_THREADS = int(os.getenv("TTS_CPU_THREADS", "4"))
TTS_LOCAL_SPEED = float(os.getenv("TTS_LOCAL_SPEED", "1.05"))
EDGE_TTS_TIMEOUT = float(os.getenv("EDGE_TTS_TIMEOUT", "4.0"))

HOTWORD_REPLACE = {
    "小爱": "小艾",
    "一二三二": "ESP32",
    "赫德": "herdr",
    "喝的": "herdr",
    "喝了": "herdr",
    "黑的": "herdr",
    "赫德尔": "herdr",
}

asr_recognizer = None
local_tts_engine = None
asr_lock = threading.Lock()
tts_lock = threading.Lock()


def init_models():
    """加载本地 Paraformer ASR 与可选 MeloTTS 离线语音模型。"""
    global asr_recognizer, local_tts_engine

    if asr_recognizer is None:
        if not os.path.exists(PARAFORMER_MODEL) or not os.path.exists(PARAFORMER_TOKENS):
            raise FileNotFoundError(f"未找到 Paraformer 模型文件: {PARAFORMER_MODEL}")

        print("[ASR] 正在加载 Paraformer-zh (int8)...")
        asr_recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
            paraformer=PARAFORMER_MODEL,
            tokens=PARAFORMER_TOKENS,
            num_threads=ASR_CPU_THREADS,
            decoding_method="greedy_search",
            provider="cpu",
        )
        print("[ASR] 加载完成")

    if local_tts_engine is None:
        model_path = os.path.join(TTS_MODEL_DIR, "model.onnx")
        lexicon_path = os.path.join(TTS_MODEL_DIR, "lexicon.txt")
        tokens_path = os.path.join(TTS_MODEL_DIR, "tokens.txt")
        dict_dir = os.path.join(TTS_MODEL_DIR, "dict")

        if not os.path.exists(model_path):
            print(f"[TTS] 警告：未找到本地模型 {model_path}，将回退使用线上 Edge-TTS")
            return

        fst_candidates = ["phone.fst", "date.fst", "number.fst"]
        existing_fsts = [
            os.path.join(TTS_MODEL_DIR, f)
            for f in fst_candidates
            if os.path.exists(os.path.join(TTS_MODEL_DIR, f))
        ]

        print("[TTS] 正在预加载本地引擎 MeloTTS (zh_en)...")
        tts_config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=model_path,
                    lexicon=lexicon_path,
                    tokens=tokens_path,
                    dict_dir=dict_dir if os.path.isdir(dict_dir) else "",
                ),
                provider="cpu",
                num_threads=TTS_CPU_THREADS,
            ),
            rule_fsts=",".join(existing_fsts),
            max_num_sentences=1,
        )
        local_tts_engine = sherpa_onnx.OfflineTts(tts_config)
        print(f"[TTS] 本地引擎加载完成 (原生采样率: {local_tts_engine.sample_rate}Hz, 主引擎: {TTS_PRIMARY})")


def apply_hotwords(text: str) -> str:
    for wrong, right in HOTWORD_REPLACE.items():
        if wrong in text:
            text = text.replace(wrong, right)
    return text


def _decode_wav_to_16k_mono(wav_bytes: bytes) -> np.ndarray:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as w:
            nchannels = w.getnchannels()
            sampwidth = w.getsampwidth()
            framerate = w.getframerate()
            frames = w.readframes(w.getnframes())
        if not frames:
            return np.empty(0, dtype=np.float32)
        if sampwidth == 2:
            audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 1:
            audio = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sampwidth == 4:
            audio = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"unsupported sampwidth={sampwidth}")
        if nchannels > 1:
            valid = (audio.size // nchannels) * nchannels
            if valid == 0:
                return np.empty(0, dtype=np.float32)
            audio = audio[:valid].reshape(-1, nchannels).mean(axis=1)
        if framerate != 16000 and audio.size > 0:
            target_len = max(1, int(audio.size * 16000 / framerate))
            x_old = np.linspace(0.0, 1.0, audio.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
            audio = np.interp(x_new, x_old, audio).astype(np.float32)
        return audio
    except (wave.Error, ValueError):
        proc = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-i", "pipe:0", "-f", "s16le", "-acodec", "pcm_s16le",
                "-ar", "16000", "-ac", "1", "pipe:1",
            ],
            input=wav_bytes,
            capture_output=True,
            check=True,
            timeout=5,
        )
        pcm = proc.stdout
        pcm = pcm[: len(pcm) - (len(pcm) % 2)]
        if not pcm:
            return np.empty(0, dtype=np.float32)
        return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe_wav(wav_bytes: bytes) -> str:
    if asr_recognizer is None:
        raise RuntimeError("ASR recognizer not initialized")
    audio = _decode_wav_to_16k_mono(wav_bytes)
    if audio.size == 0:
        return ""

    audio = audio - np.mean(audio)
    peak = float(np.max(np.abs(audio)))
    if peak > 1e-4:
        audio = audio / peak * 0.85

    with asr_lock:
        stream = asr_recognizer.create_stream()
        stream.accept_waveform(16000, audio)
        asr_recognizer.decode_stream(stream)
        text = stream.result.text.strip()
    return apply_hotwords(text)


async def _synth_edge_tts(text: str, voice: str) -> bytes:
    if edge_tts is None:
        raise RuntimeError("edge_tts not installed")
    mp3_buf = bytearray()
    communicate = edge_tts.Communicate(text=text, voice=voice)
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            mp3_buf.extend(chunk["data"])
    if not mp3_buf:
        raise RuntimeError("Edge-TTS returned empty audio")

    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", "pipe:0", "-f", "s16le", "-acodec", "pcm_s16le",
            "-ar", "16000", "-ac", "1", "pipe:1",
        ],
        input=bytes(mp3_buf),
        capture_output=True,
        check=True,
        timeout=5,
    )
    return proc.stdout


def synth_local_melo(text: str) -> bytes:
    if local_tts_engine is None or not text:
        return b""
    with tts_lock:
        audio = local_tts_engine.generate(text, sid=0, speed=TTS_LOCAL_SPEED)
    samples = np.asarray(audio.samples, dtype=np.float32)
    if samples.size == 0:
        return b""

    src_sr = audio.sample_rate
    if src_sr != 16000:
        target_len = int(samples.size * 16000 / src_sr)
        x_old = np.linspace(0.0, 1.0, samples.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
        samples = np.interp(x_new, x_old, samples).astype(np.float32)

    pcm_int16 = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    return pcm_int16.tobytes()


def synth_pcm_with_fallback(text: str, voice: str = DEFAULT_VOICE) -> tuple[bytes, str]:
    text = re.sub(r"<tool_call>[\s\S]*?</tool_call>", "", text)
    text = re.sub(r"<[^>]+>", "", text).strip()
    if not text:
        return b"", "none"
    if TTS_PRIMARY == "melo" and local_tts_engine is not None:
        pcm = synth_local_melo(text)
        if pcm:
            return pcm, "melo"
    try:
        pcm = asyncio.run(asyncio.wait_for(_synth_edge_tts(text, voice), timeout=EDGE_TTS_TIMEOUT))
        if pcm:
            return pcm, "edge"
        raise RuntimeError("Empty PCM from Edge-TTS")
    except Exception as e:
        print(f"[TTS Fallback] Edge-TTS 失败 ({type(e).__name__}: {e}) -> 降级本地 MeloTTS")
        if local_tts_engine is not None:
            return synth_local_melo(text), "melo"
        return b"", "failed"
