import asyncio
import json
import os
import queue
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import quote

import numpy as np
import requests
import sherpa_onnx

try:
    import edge_tts
except ImportError:
    edge_tts = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ================= 0. 零依赖加载 .env =================
def load_env_file(env_path: str):
    if not os.path.exists(env_path):
        print(f"[ENV] 未找到 {env_path}，使用默认配置或系统环境变量")
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            os.environ.setdefault(key, val)
    print(f"[ENV] 已加载配置: {env_path}")


load_env_file(os.path.join(BASE_DIR, ".env"))

# ================= 1. 基础配置（全部从 .env 读取） =================
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8080"))
DEFAULT_VOICE = os.getenv("DEFAULT_VOICE", "zh-CN-XiaoxiaoNeural")
TTS_PRIMARY = os.getenv("TTS_PRIMARY", "melo").lower()  # melo（默认本地低延迟）或 edge

# 本地 ASR：Paraformer-zh (int8)
ASR_MODEL_DIR     = os.path.join(BASE_DIR, "models/sherpa-onnx-paraformer-zh-int8-2025-10-07")
PARAFORMER_MODEL  = os.path.join(ASR_MODEL_DIR, "model.int8.onnx")
PARAFORMER_TOKENS = os.path.join(ASR_MODEL_DIR, "tokens.txt")
ASR_CPU_THREADS   = int(os.getenv("ASR_CPU_THREADS", "4"))

# 本地 TTS：MeloTTS 中英混读
TTS_MODEL_DIR    = os.path.join(BASE_DIR, "models/vits-melo-tts-zh_en")
TTS_CPU_THREADS  = int(os.getenv("TTS_CPU_THREADS", "4"))
TTS_LOCAL_SPEED  = float(os.getenv("TTS_LOCAL_SPEED", "1.05"))
EDGE_TTS_TIMEOUT = float(os.getenv("EDGE_TTS_TIMEOUT", "4.0"))

HOTWORD_REPLACE = {
    "小爱": "小艾",
    "一二三二": "ESP32",
}

LLM_BASE_URL    = os.getenv("LLM_BASE_URL", "https://api.siliconflow.cn/v1").rstrip("/")
LLM_API_KEY     = os.getenv("LLM_API_KEY", "")
LLM_MODEL       = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.7"))
LLM_MAX_TOKENS  = int(os.getenv("LLM_MAX_TOKENS", "100"))
MAX_HISTORY     = int(os.getenv("MAX_HISTORY", "12"))
SYSTEM_PROMPT   = os.getenv(
    "SYSTEM_PROMPT",
    "你是一个可爱的桌面小机器人助手。回复要口语化、简洁（严格控制在40字以内），"
    "不要使用 Markdown 符号或表情符号。"
    "请在每次回复的最开头用方括号标注情绪，只能是 [normal]、[happy] 或 [thinking] 之一。",
)

chat_history = []
asr_recognizer = None
local_tts_engine = None
http_session = requests.Session()

STRONG_PUNCT = set("。！？!?;\n；")
WEAK_PUNCT   = set("，,：:")


# ================= 2. 初始化本地 ASR 与本地 TTS =================
def init_models():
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


# ================= 3. 本地 ASR =================
def apply_hotwords(text: str) -> str:
    for wrong, right in HOTWORD_REPLACE.items():
        if wrong in text:
            text = text.replace(wrong, right)
    return text


def transcribe_wav(wav_bytes: bytes) -> str:
    pcm_bytes = wav_bytes[44:]
    pcm_bytes = pcm_bytes[: len(pcm_bytes) - (len(pcm_bytes) % 2)]
    if not pcm_bytes:
        return ""

    audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    audio = audio - np.mean(audio)
    peak = float(np.max(np.abs(audio)))
    if peak > 1e-4:
        audio = audio / peak * 0.85

    stream = asr_recognizer.create_stream()
    stream.accept_waveform(16000, audio)
    asr_recognizer.decode_stream(stream)
    return apply_hotwords(stream.result.text.strip())


# ================= 4. LLM 流式生成 + 按标点切句 =================
def llm_stream_worker(user_text: str, emotion_box: dict, emotion_ready: threading.Event, sentence_q: queue.Queue):
    global chat_history
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + chat_history + [
        {"role": "user", "content": user_text}
    ]
    url = f"{LLM_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        "temperature": LLM_TEMPERATURE,
        "max_tokens": LLM_MAX_TOKENS,
        "stream": True,
    }

    full_clean_reply = []
    prefix_buf = ""
    emotion_parsed = False
    seg_buf = ""
    sent_any_sentence = False

    try:
        with http_session.post(url, headers=headers, json=payload, stream=True, timeout=25) as resp:
            resp.raise_for_status()
            resp.encoding = "utf-8"
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line or not raw_line.startswith("data:"):
                    continue
                data_str = raw_line[5:].strip()
                if data_str == "[DONE]":
                    break

                try:
                    chunk_json = json.loads(data_str)
                except json.JSONDecodeError as je:
                    print(f"[Chat] SSE 行截断，提前结束流: {je}")
                    break

                choices = chunk_json.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta", {}).get("content") or ""
                if not delta:
                    continue

                if not emotion_parsed:
                    prefix_buf += delta
                    if prefix_buf.startswith("["):
                        if "]" in prefix_buf:
                            m = re.match(r"^\[(normal|happy|thinking)\]\s*(.*)$", prefix_buf, re.IGNORECASE | re.DOTALL)
                            if m:
                                emotion_box["emotion"] = m.group(1).lower()
                                rest = m.group(2)
                            else:
                                rest = prefix_buf
                            emotion_parsed = True
                            emotion_ready.set()
                            delta = rest
                        elif len(prefix_buf) > 16:
                            emotion_parsed = True
                            emotion_ready.set()
                            delta = prefix_buf
                        else:
                            continue
                    else:
                        emotion_parsed = True
                        emotion_ready.set()
                        delta = prefix_buf

                if not delta:
                    continue

                full_clean_reply.append(delta)

                for ch in delta:
                    seg_buf += ch
                    # 首句满 4 字遇弱标点即切，后续按 6 字切，压低首包延迟
                    weak_min_len = 4 if not sent_any_sentence else 6
                    if ch in STRONG_PUNCT or (ch in WEAK_PUNCT and len(seg_buf) >= weak_min_len):
                        clean_seg = seg_buf.strip()
                        if clean_seg:
                            sentence_q.put(clean_seg)
                            sent_any_sentence = True
                        seg_buf = ""

        if not emotion_parsed:
            emotion_ready.set()
            if prefix_buf.strip():
                sentence_q.put(prefix_buf.strip())
                sent_any_sentence = True
                full_clean_reply.append(prefix_buf.strip())
        elif seg_buf.strip():
            sentence_q.put(seg_buf.strip())
            sent_any_sentence = True

        final_text = "".join(full_clean_reply).strip()
        if final_text:
            chat_history.append({"role": "user", "content": user_text})
            chat_history.append({"role": "assistant", "content": final_text})
            if len(chat_history) > MAX_HISTORY:
                chat_history = chat_history[-MAX_HISTORY:]
            print(f"[Chat] LLM 完成 [{emotion_box['emotion']}]: {final_text}")

    except Exception as e:
        print(f"[Chat] LLM Stream Error: {e}")
        if not emotion_parsed:
            emotion_ready.set()
    finally:
        if not sent_any_sentence:
            sentence_q.put("抱歉，刚才回答被中断了，请换个问题试试。")
        sentence_q.put(None)


# ================= 5. 双引擎 TTS（默认本地 MeloTTS 主用，支持切换 Edge-TTS） =================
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
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-i", "pipe:0",
            "-f", "s16le",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            "pipe:1",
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


# ================= 6. HTTP 路由处理 =================
class RobotServerHandler(BaseHTTPRequestHandler):
    def send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Expose-Headers", "X-Emotion, X-User-Text, X-TTS-Engine")

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_cors_headers()
        self.end_headers()

    def do_GET(self):
        if self.path in ("/", "/index.html", "/test.html"):
            html_path = os.path.join(BASE_DIR, "test.html")
            if not os.path.exists(html_path):
                self.send_json_error(404, "test.html not found")
                return
            with open(html_path, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_cors_headers()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_json_error(404, "not found")

    def send_json_error(self, code: int, msg: str):
        self.send_response(code)
        self.send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.end_headers()
        self.wfile.write(json.dumps({"error": msg}, ensure_ascii=False).encode("utf-8"))

    def send_empty_ok(self):
        self.send_response(200)
        self.send_cors_headers()
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", "0")
        self.send_header("X-Emotion", "normal")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_POST(self):
        content_len = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_len) if content_len > 0 else b""

        if self.path == "/tts":
            try:
                data = json.loads(raw_body.decode("utf-8"))
                text = str(data.get("text", "")).strip()
                voice = str(data.get("voice", DEFAULT_VOICE)).strip() or DEFAULT_VOICE
                if not text:
                    return self.send_json_error(400, "text is required")
                pcm_data, engine = synth_pcm_with_fallback(text, voice)
                self.send_response(200)
                self.send_cors_headers()
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(pcm_data)))
                self.send_header("X-Emotion", "happy")
                self.send_header("X-TTS-Engine", engine)
                self.end_headers()
                self.wfile.write(pcm_data)
            except BrokenPipeError:
                pass
            except Exception as e:
                self.send_json_error(500, str(e))
            return

        if self.path == "/chat":
            if len(raw_body) < 44:
                return self.send_json_error(400, "invalid wav audio")

            t0 = time.time()
            try:
                user_text = transcribe_wav(raw_body)
                t1 = time.time()
                print(f"[Chat] ASR ({t1 - t0:.2f}s): {user_text}")

                if not user_text:
                    print("[Chat] 识别为空，静默忽略\n")
                    self.send_empty_ok()
                    return

                emotion_box = {"emotion": "normal"}
                emotion_ready = threading.Event()
                sentence_q = queue.Queue()

                worker = threading.Thread(
                    target=llm_stream_worker,
                    args=(user_text, emotion_box, emotion_ready, sentence_q),
                    daemon=True,
                )
                worker.start()

                emotion_ready.wait(timeout=10.0)
                self.send_response(200)
                self.send_cors_headers()
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("X-Emotion", emotion_box["emotion"])
                self.send_header("X-User-Text", quote(user_text))
                self.send_header("Connection", "close")
                self.end_headers()

                first_audio_sent = False
                total_bytes = 0
                while True:
                    seg = sentence_q.get()
                    if seg is None:
                        break

                    t_seg = time.time()
                    pcm_chunk, engine = synth_pcm_with_fallback(seg, DEFAULT_VOICE)
                    if pcm_chunk:
                        self.wfile.write(pcm_chunk)
                        self.wfile.flush()
                        total_bytes += len(pcm_chunk)
                        if not first_audio_sent:
                            first_audio_sent = True
                            print(f"[Chat] 首句出声 TTFA: {time.time() - t0:.2f}s [{engine}] | 首句: 「{seg}」({len(pcm_chunk)}B)")
                        else:
                            print(f"[Chat] 续句推送 ({time.time() - t_seg:.2f}s) [{engine}]: 「{seg}」({len(pcm_chunk)}B)")

                print(f"[Chat] 流式结束 | 总耗时: {time.time() - t0:.2f}s | 总音频: {total_bytes} bytes\n")

            except BrokenPipeError:
                print("[Chat] 客户端提前断开连接")
            except Exception as e:
                print(f"[Chat] Error: {e}")
            return

        self.send_json_error(404, "not found")

    def log_message(self, format, *args):
        print(f"[HTTP] {self.address_string()} - {format % args}")


if __name__ == "__main__":
    init_models()
    server = ThreadingHTTPServer((HOST, PORT), RobotServerHandler)
    print(f"Robot streaming server running on http://{HOST}:{PORT}")
    print(f"Web test console: http://127.0.0.1:{PORT}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()