#!/usr/bin/env python3
"""跑数据期间临时把 Clash 切到规则模式，跑完切回原模式。

背景（2026-11-04）：Clash Verge 被设成「全局模式 + TUN」，所有流量（含通达信
7709、东财 API 这些国内专线）都被塞进代理隧道 → TDX 全超时、东财不通，
跑数据必崩（10/23 卡 4.5 小时那次就是代理）。TUN 模式下只关系统代理没用，
路由在网卡层就被劫持了。

做法：通过 mihomo 的 named pipe API（跟 Clash Verge 界面点「规则」是同一条路）
PATCH /configs 临时切到 rule，TUN 保持开启（Claude 通道不受影响）；跑完 restore
写回原模式。状态存 .tmp/clash_mode_state.json，嵌套调用时保留最外层原始值。

用法：
    python clashes_mode.py save      # 记下当前模式并切到 rule
    python clash_mode.py restore     # 按记录切回
    python clash_mode.py status      # 看当前模式与记录

设计原则：Clash 没开 / API 连不上 → 只告警不失败，让流水线自己撞墙报错，
不要因为代理工具状态把跑数据拦死。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATE_FILE = PROJECT_ROOT / ".tmp" / "clash_mode_state.json"

PIPE_ROOT = chr(92) * 2 + "." + chr(92) + "pipe" + chr(92)
VERGE_DIR = Path(
    os.environ.get(
        "CLASH_VERGE_DIR",
        str(Path.home() / "AppData/Roaming/io.github.clash-verge-rev.clash-verge-rev"),
    )
)
PIPE_TIMEOUT = 15.0


def _pipe_candidates() -> list[str]:
    try:
        names = os.listdir(PIPE_ROOT)
    except OSError:
        return []
    return [PIPE_ROOT + n for n in names if n.lower().startswith("verge-mihomo")]


def _secret() -> str:
    """从 Clash Verge 生成的 config.yaml 里读 external-controller 的 secret。"""
    try:
        for line in (VERGE_DIR / "config.yaml").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("secret:"):
                value = line.split(":", 1)[1].strip()
                if value:
                    return value
    except OSError:
        pass
    return "set-your-secret"


def _request(pipe: str, method: str, path: str, body: dict | None, secret: str):
    """向 mihomo 的 pipe 发一条 HTTP 请求，返回 (status, body_text)。"""
    payload = json.dumps(body).encode() if body is not None else b""
    raw = (
        f"{method} {path} HTTP/1.1\r\n"
        "Host: localhost\r\n"
        f"Authorization: Bearer {secret}\r\n"
        "Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        "Connection: close\r\n\r\n"
    ).encode() + payload

    result = {}

    def worker():
        try:
            with open(pipe, "r+b", buffering=0) as handle:
                handle.write(raw)
                buf = b""
                while len(buf) < 2_000_000:
                    chunk = handle.read(8192)
                    if not chunk:
                        break
                    buf += chunk
                result["data"] = buf
        except Exception as exc:  # noqa: BLE001 - 任何异常都要降级成告警
            result["error"] = f"{type(exc).__name__}: {exc}"

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(PIPE_TIMEOUT)
    if thread.is_alive():
        return None, "超时（内核无响应）"
    if "error" in result:
        return None, result["error"]

    text = result.get("data", b"").decode("utf-8", "replace")
    head, _, body_text = text.partition("\r\n\r\n")
    status = head.splitlines()[0] if head else ""
    return status, body_text


def api(method: str, path: str, body: dict | None = None):
    """依次试各个 verge-mihomo pipe，第一个应答的即可。"""
    secret = _secret()
    errors = []
    for pipe in _pipe_candidates():
        status, text = _request(pipe, method, path, body, secret)
        if status is None:
            errors.append(f"{Path(pipe).name}: {text}")
            continue
        return status, text
    raise RuntimeError("连不上 Clash 内核；" + ("; ".join(errors) if errors else "未发现 verge-mihomo 管道"))


def get_configs() -> dict:
    status, text = api("GET", "/configs")
    if not status.startswith("HTTP/1.1 200"):
        raise RuntimeError(f"GET /configs 失败: {status} {text[:200]}")
    return json.loads(text)


def set_mode(mode: str) -> None:
    status, text = api("PATCH", "/configs", {"mode": mode})
    if not status.startswith("HTTP/1.1 20"):
        raise RuntimeError(f"PATCH /configs mode={mode} 失败: {status} {text[:200]}")


def cmd_save() -> int:
    try:
        cfg = get_configs()
    except Exception as exc:  # noqa: BLE001
        print(f"[clash] WARN 读不到 Clash 状态，跳过模式切换：{exc}")
        return 0

    mode = cfg.get("mode", "?")
    tun = bool(cfg.get("tun", {}).get("enable"))
    if STATE_FILE.exists():
        print(f"[clash] 已有状态文件，保留最外层原模式: {STATE_FILE}")
    else:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(
            json.dumps(
                {"mode": mode, "tun": tun, "saved_at": datetime.now().isoformat(timespec="seconds")},
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        print(f"[clash] 记录原模式: {mode} (tun={tun})")

    if mode == "rule":
        print("[clash] 已是规则模式，无需切换")
        return 0
    try:
        set_mode("rule")
        print(f"[clash] 已切到规则模式（原 {mode}），国内线路恢复直连")
    except Exception as exc:  # noqa: BLE001
        print(f"[clash] WARN 切换规则模式失败：{exc}")
    return 0


def cmd_restore() -> int:
    if not STATE_FILE.exists():
        print("[clash] 无状态文件，跳过恢复")
        return 0
    try:
        state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[clash] WARN 状态文件损坏，跳过恢复：{exc}")
        return 0

    mode = state.get("mode") or "rule"
    try:
        current = get_configs().get("mode")
        set_mode(mode)
        print(f"[clash] 已恢复模式: {current} -> {mode}")
    except Exception as exc:  # noqa: BLE001
        print(f"[clash] WARN 恢复模式失败（当前停在规则模式，不影响使用）：{exc}")
        return 0
    STATE_FILE.unlink(missing_ok=True)
    return 0


def cmd_status() -> int:
    try:
        cfg = get_configs()
        print(f"[clash] 当前模式: {cfg.get('mode')}  tun={cfg.get('tun', {}).get('enable')}")
    except Exception as exc:  # noqa: BLE001
        print(f"[clash] 读不到内核状态：{exc}")
    if STATE_FILE.exists():
        print(f"[clash] 记录中的原模式: {STATE_FILE.read_text(encoding='utf-8').strip()}")
    else:
        print("[clash] 无记录（未处于跑数据临时切换状态）")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="跑数据期间临时切换 Clash 模式")
    parser.add_argument("action", choices=("save", "restore", "status"))
    args = parser.parse_args()
    return {"save": cmd_save, "restore": cmd_restore, "status": cmd_status}[args.action]()


if __name__ == "__main__":
    sys.exit(main())
