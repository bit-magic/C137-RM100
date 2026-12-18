"""C137-RM100 服务端核心包，自动加载根目录 .env 并提供统一目录常量。"""

import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB_DIR = os.path.join(ROOT_DIR, "web")
DATA_DIR = os.path.join(ROOT_DIR, "data")


def load_env_file(env_path: str | None = None):
    target = env_path or os.path.join(ROOT_DIR, ".env")
    if not os.path.exists(target):
        print(f"[ENV] 未找到 {target}，使用默认配置或系统环境变量")
        return
    with open(target, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            os.environ.setdefault(key, val)
    print(f"[ENV] 已加载配置: {target}")


load_env_file()
