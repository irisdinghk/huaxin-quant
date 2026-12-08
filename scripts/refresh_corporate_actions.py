#!/usr/bin/env python3
"""用 pytdx 刷新 backtest.py 的除权缓存。

背景：mootdx 客户端（scripts/data/market_data.py 的 TDXSource）在本机取不到
数据（bars() 全部返回 0 行），导致 backtest.py 的 load_corporate_actions()
在缓存缺失/过期时走网络必然失败，整个面板发布中断。

pytdx 直连同一批行情服务器则完全正常（前端筛选 01-screen1.py 一直在用）。
两者取 xdxr 的字段一致：category/fenhong/songzhuangu/peigu/peigujia。

本脚本：
  1. 从 corporate_action_syncs 表读出 backtest 需要的股票列表
  2. 用 pytdx 拉取每只的除权事件，只保留 cat==1（除权除息）
  3. 按 backtest.py 期望的格式写入
     cache/market_data/corporate_actions/{code}.json
  4. fetched_at 写成当前时间，使 load_corporate_actions 的
     `fetched_date >= through_date` 判断通过，直接命中缓存不再走网络

用法: python scripts/refresh_corporate_actions.py [--date YYYY-MM-DD] [--force]
"""
import argparse
import json
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DB_PATH = ROOT / "cache" / "market_data" / "market_data.sqlite"
CACHE_DIR = ROOT / "cache" / "market_data" / "corporate_actions"

TDX_SERVERS = [
    ("180.153.18.170", 7709),
    ("60.12.136.250", 7709),
    ("115.238.56.198", 7709),
    ("60.191.117.167", 7709),
]


def required_codes(all_market: bool = False) -> list[str]:
    """backtest 需要的股票。

    默认取 corporate_action_syncs 表里出现过的 code；
    all_market=True 时改为全 A 股（backtest 的 mature_codes 来自历史结构
    选股事件，不限于当前池子，只有全市场预取才能一次覆盖）。
    """
    if all_market:
        conn = sqlite3.connect(DB_PATH)
        codes = [r[0] for r in conn.execute(
            "SELECT DISTINCT code FROM securities WHERE is_st=0"
        )]
        conn.close()
        return sorted(codes)

    conn = sqlite3.connect(DB_PATH)
    codes = [r[0] for r in conn.execute("SELECT DISTINCT code FROM corporate_action_syncs")]
    conn.close()
    return sorted(codes)


def to_actions(records) -> list[dict]:
    """pytdx get_xdxr_info -> backtest 期望的 actions 列表。只保留 cat==1。"""
    actions = []
    for row in records or []:
        if int(row.get("category") or 0) != 1:
            continue
        actions.append({
            "date": f"{int(row['year']):04d}-{int(row['month']):02d}-{int(row['day']):02d}",
            "cash_dividend_per_10": float(row.get("fenhong") or 0.0),
            "bonus_shares_per_10": float(row.get("songzhuangu") or 0.0),
            "rights_shares_per_10": float(row.get("peigu") or 0.0),
            "rights_price": float(row.get("peigujia") or 0.0),
        })
    actions.sort(key=lambda item: item["date"])
    return actions


def market_of(code: str) -> int:
    return 1 if code.startswith("6") else 0


def main():
    parser = argparse.ArgumentParser(description="用 pytdx 刷新 backtest 除权缓存")
    parser.add_argument("--date", default=None,
                        help="只刷新 fetched_at 早于该日期的缓存（YYYY-MM-DD），默认全部")
    parser.add_argument("--force", action="store_true", help="忽略已有缓存，全部重拉")
    parser.add_argument("--all-market", action="store_true",
                        help="预取全市场 A 股（backtest 的历史选股事件不限于当前池子）")
    args = parser.parse_args()

    from pytdx.hq import TdxHq_API

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    codes = required_codes(all_market=args.all_market)
    print(f"需要缓存的股票: {len(codes)} 只")

    # 决定哪些要刷新
    todo = []
    for code in codes:
        path = CACHE_DIR / f"{code}.json"
        if args.force or not path.exists():
            todo.append(code)
            continue
        if args.date:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                fetched = str(payload.get("fetched_at") or "")[:10]
                if fetched < args.date:
                    todo.append(code)
            except Exception:
                todo.append(code)

    if not todo:
        print("全部缓存都是最新的，无需刷新")
        return 0

    print(f"待刷新: {len(todo)} 只")

    api = TdxHq_API()
    connected = False
    for host, port in TDX_SERVERS:
        try:
            if api.connect(host, port):
                print(f"已连接 {host}:{port}")
                connected = True
                break
        except Exception:
            continue
    if not connected:
        print("ERROR: 无法连接任何 TDX 服务器")
        return 1

    now = datetime.now().isoformat(timespec="seconds")
    ok = fail = 0
    failed_codes = []
    t0 = time.time()
    try:
        for i, code in enumerate(todo, 1):
            try:
                records = api.get_xdxr_info(market_of(code), code)
                actions = to_actions(records)
                payload = {
                    "code": code,
                    "source": "tdx_xdxr",
                    "fetched_at": now,
                    "actions": actions,
                }
                (CACHE_DIR / f"{code}.json").write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                ok += 1
            except Exception as exc:
                fail += 1
                failed_codes.append(code)
                print(f"  [{i}/{len(todo)}] {code} 失败: {exc}")
            if i % 20 == 0:
                print(f"  进度 {i}/{len(todo)}  成功 {ok} 失败 {fail}  ({time.time()-t0:.0f}s)")
    finally:
        api.disconnect()

    print(f"\n完成: 成功 {ok} 失败 {fail}  ({time.time()-t0:.0f}s)")
    if failed_codes:
        print("失败代码:", ", ".join(failed_codes[:20]))
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
