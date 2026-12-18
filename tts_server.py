"""向后兼容入口：保留 `python tts_server.py` 启动方式，实际逻辑已迁至 server.py。"""

from server import RobotServerHandler, main, runtime

__all__ = ["RobotServerHandler", "runtime", "main"]

if __name__ == "__main__":
    main()
