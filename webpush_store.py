"""Web Push (VAPID) key management, subscription persistence, and async dispatch."""

import json
import os
import threading
import time
from typing import Any

from cryptography.hazmat.primitives import serialization

try:
    from py_vapid import Vapid, b64urlencode
    from pywebpush import WebPushException, webpush

    PUSH_AVAILABLE = True
except ImportError:  # pragma: no cover - optional fallback when deps missing
    Vapid = None
    b64urlencode = None
    WebPushException = Exception
    webpush = None
    PUSH_AVAILABLE = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
VAPID_FILE = os.path.join(DATA_DIR, "vapid_keys.json")
SUBS_FILE = os.path.join(DATA_DIR, "push_subscriptions.json")

VAPID_SUBJECT = os.getenv("VAPID_SUBJECT", "mailto:c137-rm100@example.com").strip() or "mailto:c137-rm100@example.com"
PUSH_TIMEOUT = float(os.getenv("PUSH_TIMEOUT", "8.0"))

_store_lock = threading.Lock()
_vapid_instance = None
_vapid_public_b64 = ""
_subscriptions: dict[str, dict[str, Any]] = {}
_subs_loaded = False


def _ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def _atomic_write_json(path: str, payload: Any, mode: int = 0o600):
    _ensure_data_dir()
    tmp_path = f"{path}.tmp.{threading.get_ident()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.chmod(tmp_path, mode)
    os.replace(tmp_path, path)


def _extract_public_b64(vapid_obj) -> str:
    raw_pub = vapid_obj.public_key.public_bytes(
        serialization.Encoding.X962,
        serialization.PublicFormat.UncompressedPoint,
    )
    encoded = b64urlencode(raw_pub)
    return encoded.decode("ascii") if isinstance(encoded, bytes) else str(encoded)


def _load_vapid():
    global _vapid_instance, _vapid_public_b64
    if not PUSH_AVAILABLE:
        return None, ""
    if _vapid_instance is not None and _vapid_public_b64:
        return _vapid_instance, _vapid_public_b64

    env_priv = os.getenv("VAPID_PRIVATE_KEY", "").strip()
    if env_priv:
        if "BEGIN" in env_priv:
            v = Vapid.from_pem(env_priv.replace("\\n", "\n").encode("utf-8"))
        elif os.path.exists(env_priv):
            v = Vapid.from_file(env_priv)
        else:
            v = Vapid.from_raw(env_priv.encode("ascii"))
        _vapid_instance = v
        _vapid_public_b64 = os.getenv("VAPID_PUBLIC_KEY", "").strip() or _extract_public_b64(v)
        return _vapid_instance, _vapid_public_b64

    if os.path.exists(VAPID_FILE):
        try:
            with open(VAPID_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            pem_str = saved.get("private_pem", "")
            if pem_str:
                v = Vapid.from_pem(pem_str.encode("utf-8"))
                _vapid_instance = v
                _vapid_public_b64 = saved.get("public_key") or _extract_public_b64(v)
                return _vapid_instance, _vapid_public_b64
        except Exception as e:
            print(f"[WebPush] 读取 VAPID 密钥失败，将重新生成: {e}")

    v = Vapid()
    v.generate_keys()
    pub_b64 = _extract_public_b64(v)
    pem_bytes = v.private_pem()
    _atomic_write_json(
        VAPID_FILE,
        {
            "public_key": pub_b64,
            "private_pem": pem_bytes.decode("utf-8"),
            "created_at": int(time.time()),
        },
        mode=0o600,
    )
    _vapid_instance = v
    _vapid_public_b64 = pub_b64
    print(f"[WebPush] 已生成并保存 VAPID 密钥对 -> {VAPID_FILE}")
    return _vapid_instance, _vapid_public_b64


def _load_subscriptions_locked():
    global _subscriptions, _subs_loaded
    if _subs_loaded:
        return
    _subs_loaded = True
    if not os.path.exists(SUBS_FILE):
        return
    try:
        with open(SUBS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            _subscriptions = {
                str(k): v
                for k, v in data.items()
                if isinstance(v, dict) and v.get("endpoint") and isinstance(v.get("keys"), dict)
            }
    except Exception as e:
        print(f"[WebPush] 读取订阅文件失败: {e}")
        _subscriptions = {}


def _save_subscriptions_locked():
    _atomic_write_json(SUBS_FILE, _subscriptions, mode=0o600)


def init_webpush():
    """Initialize VAPID keys and load stored subscriptions on startup."""
    with _store_lock:
        _load_subscriptions_locked()
        if PUSH_AVAILABLE:
            _load_vapid()
            print(f"[WebPush] 就绪 | 已加载订阅数: {len(_subscriptions)}")
        else:
            print("[WebPush] 未安装 pywebpush，Web Push 推送不可用")


def get_config() -> dict[str, Any]:
    with _store_lock:
        _load_subscriptions_locked()
        _, pub_b64 = _load_vapid()
        return {
            "available": PUSH_AVAILABLE,
            "publicKey": pub_b64,
            "subscriptionCount": len(_subscriptions),
        }


def save_subscription(
    subscription: dict[str, Any],
    notify_types: str = "all",
    skip_if_focused: bool = True,
) -> int:
    if not isinstance(subscription, dict):
        raise ValueError("subscription must be an object")
    endpoint = str(subscription.get("endpoint", "")).strip()
    keys = subscription.get("keys")
    if not endpoint.startswith("http") or not isinstance(keys, dict):
        raise ValueError("invalid subscription endpoint or keys")
    p256dh = str(keys.get("p256dh", "")).strip()
    auth = str(keys.get("auth", "")).strip()
    if not p256dh or not auth:
        raise ValueError("subscription keys.p256dh and keys.auth are required")

    norm_types = "blocked" if str(notify_types).strip().lower() == "blocked" else "all"
    now = int(time.time())

    with _store_lock:
        _load_subscriptions_locked()
        prev = _subscriptions.get(endpoint, {})
        _subscriptions[endpoint] = {
            "endpoint": endpoint,
            "keys": {"p256dh": p256dh, "auth": auth},
            "notify_types": norm_types,
            "skip_if_focused": bool(skip_if_focused),
            "created_at": prev.get("created_at", now),
            "updated_at": now,
        }
        _save_subscriptions_locked()
        return len(_subscriptions)


def remove_subscription(endpoint: str) -> int:
    ep = str(endpoint or "").strip()
    with _store_lock:
        _load_subscriptions_locked()
        if ep and ep in _subscriptions:
            del _subscriptions[ep]
            _save_subscriptions_locked()
        return len(_subscriptions)


def _send_to_targets(
    targets: list[dict[str, Any]],
    payload: dict[str, Any],
    alert_kind: str = "",
) -> dict[str, Any]:
    if not PUSH_AVAILABLE:
        return {"ok": False, "sent": 0, "failed": 0, "errors": ["pywebpush is not installed"]}

    with _store_lock:
        vapid_obj, _ = _load_vapid()
    if vapid_obj is None:
        return {"ok": False, "sent": 0, "failed": 0, "errors": ["VAPID key unavailable"]}

    sent = 0
    failed = 0
    errors: list[str] = []
    expired_endpoints: list[str] = []

    for sub in targets:
        if alert_kind and sub.get("notify_types") == "blocked" and alert_kind != "blocked":
            continue

        msg_payload = dict(payload)
        if "skipIfFocused" not in msg_payload:
            msg_payload["skipIfFocused"] = bool(sub.get("skip_if_focused", True))

        sub_info = {
            "endpoint": sub["endpoint"],
            "keys": sub["keys"],
        }
        try:
            webpush(
                subscription_info=sub_info,
                data=json.dumps(msg_payload, ensure_ascii=False),
                vapid_private_key=vapid_obj,
                vapid_claims={"sub": VAPID_SUBJECT},
                ttl=300,
                timeout=PUSH_TIMEOUT,
            )
            sent += 1
        except WebPushException as e:
            status_code = getattr(getattr(e, "response", None), "status_code", None)
            if status_code in (404, 410):
                expired_endpoints.append(sub["endpoint"])
            failed += 1
            errors.append(f"HTTP {status_code}: {e}")
            print(f"[WebPush] 推送失败 (HTTP {status_code}): {e}")
        except Exception as e:
            failed += 1
            errors.append(str(e))
            print(f"[WebPush] 推送异常: {e}")

    if expired_endpoints:
        with _store_lock:
            _load_subscriptions_locked()
            removed = 0
            for ep in expired_endpoints:
                if ep in _subscriptions:
                    del _subscriptions[ep]
                    removed += 1
            if removed:
                _save_subscriptions_locked()
                print(f"[WebPush] 已清理失效订阅 {removed} 条")

    return {"ok": sent > 0 or failed == 0, "sent": sent, "failed": failed, "errors": errors[:5]}


def send_test_push(endpoint: str = "", body: str = "") -> dict[str, Any]:
    with _store_lock:
        _load_subscriptions_locked()
        if endpoint:
            sub = _subscriptions.get(endpoint)
            targets = [dict(sub)] if sub else []
        else:
            targets = [dict(v) for v in _subscriptions.values()]

    if not targets:
        return {"ok": False, "sent": 0, "failed": 0, "errors": ["没有已保存的推送订阅"]}

    payload = {
        "type": "test",
        "title": "C137-RM100 · 测试通知",
        "body": body or "Web Push 推送通道已打通，后台与锁屏状态也可收到 Herdr 提醒。",
        "emotion": "happy",
        "tag": f"c137-test-{int(time.time())}",
        "requireInteraction": False,
        "skipIfFocused": False,
        "url": "/?mode=simple",
    }
    return _send_to_targets(targets, payload)


def dispatch_herdr_alert_async(alert_kind: str, text: str, emotion: str, pane_id: str):
    if not PUSH_AVAILABLE:
        return
    with _store_lock:
        _load_subscriptions_locked()
        targets = [dict(v) for v in _subscriptions.values()]
    if not targets:
        return

    title = "C137-RM100 · 需要确认" if alert_kind == "blocked" else "C137-RM100 · 任务完成"
    payload = {
        "type": "herdr_alert",
        "alertKind": alert_kind,
        "title": title,
        "body": text,
        "emotion": emotion,
        "pane_id": pane_id,
        "tag": f"herdr-alert-{pane_id or 'global'}",
        "requireInteraction": alert_kind == "blocked",
        "url": "/?mode=simple",
    }
    threading.Thread(
        target=_send_to_targets,
        args=(targets, payload, alert_kind),
        daemon=True,
    ).start()
