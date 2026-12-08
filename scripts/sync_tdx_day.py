#!/usr/bin/env python
"""把当天日线补进通达信 vipdoc/*/lday/*.day。

背景（2026-10-28）：16:00 的计划任务跑前端筛选时，通达信客户端还没下载当天
日线（实测 21:27~21:30 才写完），本地 .day 停在上一交易日，01-screen1.py 的
数据新鲜度校验直接中止 —— 10/26、10/27 连续两天定时任务失败都栽在这。

本脚本用 TDX modern 握手拉当天那 1 根日线（全市场约 10 秒，10 线程），
校验后追加写入 .day。通达信当晚下载时会用同样的内容覆盖，两边不冲突。

安全措施：
  - 只追加，不重写已有记录；写入前记下文件字节数，任一只校验失败立即截断回滚
  - 每条都校验 OHLC 边界（high/low 与 open/close 的关系）、价格为正、量大于 0
  - 停牌股（网络返回的最后一根早于目标日）一律跳过，不写占位行
  - --dry-run 只报告不落盘

用法：
    python sync_tdx_day.py              # 自动判断今天要不要补
    python sync_tdx_day.py --dry-run    # 只看会写什么
    python sync_tdx_day.py --date 20261027 --force   # 强制补指定日
"""

from __future__ import annotations

import argparse
import glob
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

RECORD = struct.Struct("<IIIIIfII")
TDX_DIR = Path(os.environ.get("TDX_DIR", "C:/Program Files/new_tdx"))
VIPDOC = TDX_DIR / "vipdoc"

# A 股代码前缀（与前端筛选 / huaxin 同口径）
A_SHARE_PREFIXES = (
    "600", "601", "603", "605", "688", "689",
    "000", "001", "002", "003", "300", "301",
)

WORKERS = 10
LOOKBACK_SESSIONS = 2      # 每股拉最近 2 根，用来判断是否停牌


def _market_of(code: str) -> str:
    return "sh" if code[0] in "69" else "sz"


def _day_path(code: str) -> Path:
    market = _market_of(code)
    return VIPDOC / market / "lday" / f"{market}{code}.day"


def _last_record(path: Path):
    """读 .day 最后一条记录，返回 (date, dict) 或 (None, None)。"""
    try:
        size = path.stat().st_size
        if size < RECORD.size:
            return None, None
        with path.open("rb") as handle:
            handle.seek(size - RECORD.size)
            raw = handle.read(RECORD.size)
        if len(raw) < RECORD.size:
            return None, None
        date, opn, high, low, close, amount, volume, _ = RECORD.unpack(raw)
        if date < 20000101:
            return None, None
        return date, {"close": close / 100.0, "volume": volume}
    except OSError:
        return None, None


def scan_local_codes():
    """扫出本机所有 A 股 .day 文件及其最后交易日。"""
    codes = {}
    latest_counter = {}
    total = 0
    for market in ("sh", "sz"):
        for path in glob.glob(str(VIPDOC / market / "lday" / f"{market}*.day")):
            code = os.path.basename(path)[2:8]
            if not code.startswith(A_SHARE_PREFIXES):
                continue
            total += 1
            date, _ = _last_record(Path(path))
            if date is None:
                continue
            codes[code] = date
            latest_counter[date] = latest_counter.get(date, 0) + 1
    return codes, latest_counter, total


def fetch_target_bars(codes, target_date: int):
    """用 modern 握手拉目标日那根日线。返回 {code: row_dict}。"""
    from scripts.data.tdx_client import ModernTDXQuotes, server_candidates

    nodes = [n for n in server_candidates() if n[1] in (7709, 80)] or server_candidates()
    if not nodes:
        raise RuntimeError("没有可用的通达信服务器节点")

    code_list = sorted(codes)
    chunks = [code_list[i::WORKERS] for i in range(WORKERS)]
    node_for = {i: nodes[i % len(nodes)] for i in range(WORKERS)}
    results = {}
    errors = []

    def worker(index: int, batch):
        client = None
        local = {}
        local_errors = []
        try:
            client = ModernTDXQuotes(node_for[index], timeout=8)
        except Exception as exc:
            return {}, [f"{node_for[index]}: {type(exc).__name__}" for _ in batch]
        for code in batch:
            try:
                frame = client.bars(symbol=code, frequency=9, offset=LOOKBACK_SESSIONS)
                if frame is None or frame.empty:
                    continue
                row = frame.iloc[-1]
                date = int(row["year"]) * 10000 + int(row["month"]) * 100 + int(row["day"])
                if date != target_date:
                    continue                      # 停牌股，最后交易日不是目标日
                local[code] = {
                    "date": date,
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                    "amount": float(row.get("amount") or 0.0),
                    "volume": float(row.get("vol") or 0.0) * 100.0,   # 手 → 股
                }
            except Exception as exc:
                local_errors.append(f"{code}: {type(exc).__name__}")
        try:
            client.close()
        except Exception:
            pass
        return local, local_errors

    started = time.time()
    with ThreadPoolExecutor(WORKERS) as pool:
        for local, local_errors in pool.map(lambda a: worker(*a), enumerate(chunks)):
            results.update(local)
            errors.extend(local_errors)
    return results, errors, time.time() - started


def validate(bar: dict) -> str | None:
    """返回错误说明；通过返回 None。"""
    for key in ("open", "high", "low", "close"):
        if not (bar[key] > 0):
            return f"{key} 非正数"
    if bar["high"] < max(bar["open"], bar["close"], bar["low"]):
        return "high 低于 open/close/low"
    if bar["low"] > min(bar["open"], bar["close"], bar["high"]):
        return "low 高于 open/close/high"
    if bar["volume"] <= 0:
        return "成交量为 0"
    return None


def append_records(plan, dry_run: bool):
    """逐只追加，任一失败整只回滚。返回 (写入数, 回滚数, 失败明细)。"""
    written = 0
    rolled = 0
    failures = []
    for code, bar in plan.items():
        path = _day_path(code)
        try:
            original_size = path.stat().st_size
        except OSError as exc:
            failures.append(f"{code}: 无法读取 {path}: {exc}")
            continue

        if dry_run:
            written += 1
            continue

        payload = RECORD.pack(
            bar["date"],
            int(round(bar["open"] * 100)),
            int(round(bar["high"] * 100)),
            int(round(bar["low"] * 100)),
            int(round(bar["close"] * 100)),
            float(bar["amount"]),
            int(round(bar["volume"])),
            0,
        )
        try:
            with path.open("r+b") as handle:
                handle.seek(0, os.SEEK_END)
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
                handle.seek(original_size)
                check = handle.read(RECORD.size)
            if len(check) != RECORD.size or check != payload:
                raise RuntimeError("回读校验不一致")
            date_back, *_ = RECORD.unpack(check)
            if date_back != bar["date"]:
                raise RuntimeError(f"回读日期不符: {date_back}")
            written += 1
        except Exception as exc:
            # 截断回滚
            try:
                with path.open("r+b") as handle:
                    handle.truncate(original_size)
                rolled += 1
            except Exception:
                pass
            failures.append(f"{code}: {exc}")
    return written, rolled, failures


def main():
    parser = argparse.ArgumentParser(description="把当天日线补进通达信 .day")
    parser.add_argument("--date", help="目标交易日 YYYYMMDD 或 YYMMDD（默认自动取网络最新交易日）")
    parser.add_argument("--dry-run", action="store_true", help="只报告，不写盘")
    parser.add_argument("--force", action="store_true", help="即使本地已到目标日也重写最后一条校验")
    args = parser.parse_args()

    print(f"[sync] 通达信目录: {VIPDOC}")
    if not (VIPDOC / "sh" / "lday").is_dir():
        print("[sync] ERROR: 找不到 vipdoc/sh/lday，本机没装通达信？")
        return 2

    codes, latest_counter, total = scan_local_codes()
    if not codes:
        print("[sync] ERROR: 没扫到任何 A 股 .day 文件")
        return 2
    local_latest = max(latest_counter)
    dominant = max(latest_counter.items(), key=lambda kv: kv[1])
    print(f"[sync] 本地 A 股 {total} 只（有效 {len(codes)}），"
          f"最新交易日 {dominant[0]}（{dominant[1]} 只，{dominant[1]/len(codes):.1%}）")

    # 目标日：显式指定，或探一根网络日线拿最新交易日
    if args.date:
        raw = str(args.date).strip()
        target = int("20" + raw) if len(raw) == 6 else int(raw)
    else:
        from scripts.data.tdx_client import ModernTDXQuotes, server_candidates
        nodes = server_candidates()
        target = None
        for node in nodes[:5]:
            try:
                probe = ModernTDXQuotes(node, timeout=6)
                frame = probe.bars(symbol="000001", frequency=9, offset=1)
                probe.close()
                if frame is not None and not frame.empty:
                    row = frame.iloc[-1]
                    target = int(row["year"]) * 10000 + int(row["month"]) * 100 + int(row["day"])
                    print(f"[sync] 网络最新交易日 {target}（探测节点 {node[0]}:{node[1]}）")
                    break
            except Exception:
                continue
        if target is None:
            print("[sync] ERROR: 探测不到网络最新交易日")
            return 2

    if local_latest >= target and not args.force:
        print(f"[sync] 本地最新 {local_latest} 已覆盖目标日 {target}，无需同步")
        return 0

    missing = [code for code, date in codes.items() if date < target]
    print(f"[sync] 需要补 {target} 的股票: {len(missing)} 只"
          f"（本地仍停在 {local_latest} 等更早日期）")
    if not missing:
        print("[sync] 没有需要补的股票")
        return 0

    print(f"[sync] 拉取网络日线（{WORKERS} 线程）...")
    bars, errors, elapsed = fetch_target_bars(missing, target)
    print(f"[sync] 取回 {len(bars)}/{len(missing)} 只，耗时 {elapsed:.1f}s"
          f"{f'，传输失败 {len(errors)}' if errors else ''}")

    plan = {}
    invalid = []
    for code, bar in bars.items():
        problem = validate(bar)
        if problem:
            invalid.append(f"{code}: {problem}")
        else:
            plan[code] = bar
    if invalid:
        print(f"[sync] 校验不通过 {len(invalid)} 只，已排除（前 5）: {invalid[:5]}")

    coverage = len(plan) / len(missing) if missing else 0
    print(f"[sync] 待写入 {len(plan)} 只，覆盖率 {coverage:.1%}")
    if coverage < 0.90:
        print(f"[sync] ERROR: 覆盖率仅 {coverage:.1%}（<90%），网络数据疑似不完整，放弃写入")
        return 3

    if args.dry_run:
        sample = list(plan.items())[:3]
        for code, bar in sample:
            print(f"[sync]   {code} 开{bar['open']:.2f} 高{bar['high']:.2f} "
                  f"低{bar['low']:.2f} 收{bar['close']:.2f} 量{bar['volume']:.0f}")
        print(f"[sync] --dry-run：未落盘")
        return 0

    written, rolled, failures = append_records(plan, dry_run=False)
    print(f"[sync] 已写入 {written} 只" + (f"，回滚 {rolled} 只" if rolled else ""))
    if failures:
        print(f"[sync] 写入失败 {len(failures)} 只（前 5）: {failures[:5]}")
        return 1 if written == 0 else 0

    # 回读确认
    _, after_counter, _ = scan_local_codes()
    after_dominant = max(after_counter.items(), key=lambda kv: kv[1])
    print(f"[sync] 回读：本地最新交易日 {after_dominant[0]}"
          f"（{after_dominant[1]} 只，{after_dominant[1]/len(codes):.1%}）")
    if after_dominant[0] != target:
        print(f"[sync] WARN: 回读最新 {after_dominant[0]} != 目标 {target}")
        return 1
    print(f"[sync] OK — {target} 已补齐")
    return 0


if __name__ == "__main__":
    sys.exit(main())
