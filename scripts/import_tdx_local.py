#!/usr/bin/env python3
"""从通达信本地 .day 文件导入日线到 market_data.sqlite。

背景（2026-09-19）：
    pytdx 的 get_security_bars 全线返回 None（xdxr/list/finance 均正常，
    是 K 线接口单独失效），daily.py 的 data_update 阶段无法拉取 9/18 数据。
    但本地通达信 vipdoc 下 8884 只 .day 文件已更新到 9/18，故直接从本地导入。

用法:
    python3 scripts/import_tdx_local.py --date 2026-09-18
    python3 scripts/import_tdx_local.py --date 2026-09-18 --dry-run
    python3 scripts/import_tdx_local.py --date 2026-09-18 --codes 000001,600000
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.data.market_data_service import is_a_share  # noqa: E402

TDX_DIR = Path(os.environ.get("TDX_DIR", "C:/Program Files/new_tdx"))
VIPDOC = TDX_DIR / "vipdoc"
DB_PATH = PROJECT_ROOT / "cache" / "market_data" / "market_data.sqlite"
BENCH_CONFIG = PROJECT_ROOT / "strategies" / "market-regime.json"

# .day 记录格式：<IIIIIfII —— 日期, 开, 高, 低, 收（分）, 金额（元）, 量（股）, 保留
_DAY_RECORD = struct.Struct("<IIIIIfII")


def parse_day_file(path: Path, target: str) -> tuple | None:
    """读取 .day 文件最后一条记录；若日期不等于 target 则返回 None。"""
    size = path.stat().st_size
    if size < _DAY_RECORD.size:
        return None
    with path.open("rb") as handle:
        handle.seek(size - _DAY_RECORD.size)
        date, o, h, low, c, amount, volume, _ = _DAY_RECORD.unpack(handle.read(_DAY_RECORD.size))
    if str(date) != target.replace("-", ""):
        return None
    return (
        f"{str(date)[:4]}-{str(date)[4:6]}-{str(date)[6:]}",
        o / 100.0, h / 100.0, low / 100.0, c / 100.0,
        volume / 100.0,                    # 股 → 手（与 pytdx 口径一致）
        float(amount) if amount else None,
    )


def resolve_market(prefix: str) -> int:
    return 1 if prefix in {"sh", "bj"} else 0


def collect_files(codes: set[str] | None) -> list[tuple[str, str, Path]]:
    """返回 [(code, market_dir, path), ...]，只含沪深 A 股。

    用 scripts.data.market_data_service.is_a_share 做权威判定：
    - sh 侧只认 600/601/603/605/688/689，自动剔除 sh000001 上证综指等同名指数
    - sz 侧只认 000/001/002/003/300/301，剔除 159 ETF、123/127 可转债、200 B股
    """
    found = []
    market_dirs = {"sz": 0, "sh": 1}
    for market, market_id in market_dirs.items():
        lday = VIPDOC / market / "lday"
        if not lday.is_dir():
            continue
        for name in os.listdir(lday):
            if not name.endswith(".day"):
                continue
            stem = name[2:-4]                       # sz000001.day → 000001
            if not stem.isdigit() or len(stem) != 6:
                continue
            if not is_a_share(stem, market_id):
                continue
            if codes is not None and stem not in codes:
                continue
            found.append((stem, market, lday / name))
    return found


def import_indices(conn: sqlite3.Connection, target: str, now: str) -> int:
    """导入基准指数（IDX: 前缀）。

    ingest_benchmarks 走 pytdx index()，同样受 K 线接口失效影响，
    故一并从本地 .day 导入。指数代码沿用 market-regime.json 的 benchmarks。
    """
    if not BENCH_CONFIG.exists():
        print(f"  [WARN] 未找到 {BENCH_CONFIG}，跳过指数导入")
        return 0
    benchmarks = json.loads(BENCH_CONFIG.read_text(encoding="utf-8")).get("benchmarks", {})
    rows = []
    for name, code in benchmarks.items():
        market = "sh" if code.startswith("000") else "sz"
        path = VIPDOC / market / "lday" / f"{market}{code}.day"
        if not path.exists():
            print(f"  [WARN] {name}({code}) 本地文件缺失")
            continue
        parsed = parse_day_file(path, target)
        if parsed is None:
            print(f"  [WARN] {name}({code}) 无 {target} 数据")
            continue
        trade_date, o, h, low, c, volume, amount = parsed
        rows.append((f"IDX:{code}", trade_date, o, h, low, c, volume, amount, "tdx_local", now))

    if rows:
        conn.executemany(
            """INSERT INTO daily_bars(code,trade_date,open,high,low,close,volume,amount,source,fetched_at)
               VALUES(?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(code,trade_date) DO UPDATE SET open=excluded.open,high=excluded.high,
               low=excluded.low,close=excluded.close,volume=excluded.volume,amount=excluded.amount,
               source=excluded.source,fetched_at=excluded.fetched_at""",
            rows,
        )
        conn.commit()
    print(f"  指数导入: {len(rows)}/{len(benchmarks)} 个")
    for row in rows:
        print(f"    {row[0]}: 收 {row[5]}")
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="从通达信本地 .day 文件导入日线")
    parser.add_argument("--date", required=True, help="目标交易日 YYYY-MM-DD")
    parser.add_argument("--codes", help="只导入指定代码，逗号分隔")
    parser.add_argument("--dry-run", action="store_true", help="只统计不写库")
    args = parser.parse_args()

    target = args.date
    codes = {c.strip() for c in args.codes.split(",")} if args.codes else None

    files = collect_files(codes)
    print(f"扫描到 {len(files)} 个 A 股 .day 文件（目标 {target}）")

    now = datetime.now().isoformat(timespec="seconds")
    rows = []
    skipped_other_date: dict[str, int] = {}
    for code, market, path in files:
        try:
            parsed = parse_day_file(path, target)
        except Exception as exc:
            print(f"  [WARN] {code} 读取失败: {exc}")
            continue
        if parsed is None:
            size = path.stat().st_size
            last = "空"
            if size >= _DAY_RECORD.size:
                with path.open("rb") as handle:
                    handle.seek(size - _DAY_RECORD.size)
                    (raw,) = struct.unpack("<I", handle.read(4))
                    last = str(raw)
            skipped_other_date[last] = skipped_other_date.get(last, 0) + 1
            continue
        trade_date, o, h, low, c, volume, amount = parsed
        if volume <= 0:
            continue
        rows.append((code, trade_date, o, h, low, c, volume, amount, "tdx_local", now))

    print(f"命中 {target} 的记录: {len(rows)}")
    if skipped_other_date:
        top = sorted(skipped_other_date.items(), key=lambda kv: -kv[1])[:5]
        print(f"未命中（日期不是 {target}）: {sum(skipped_other_date.values())} 只，"
              f"最后日期分布 Top5: {top}")

    if args.dry_run:
        print("[dry-run] 未写库")
        return 0
    if not rows:
        print("错误: 没有任何记录可导入", file=sys.stderr)
        return 1

    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executemany(
            """INSERT INTO daily_bars(code,trade_date,open,high,low,close,volume,amount,source,fetched_at)
               VALUES(?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(code,trade_date) DO UPDATE SET open=excluded.open,high=excluded.high,
               low=excluded.low,close=excluded.close,volume=excluded.volume,amount=excluded.amount,
               source=excluded.source,fetched_at=excluded.fetched_at""",
            rows,
        )
        # 同步 ingestion_jobs，让 daily.py 的断点续传把这一天视为已完成
        run_id = f"update_{target}"
        jobs = [(run_id, "update", r[0], target, "success", 1, None, now) for r in rows]
        conn.executemany(
            """INSERT INTO ingestion_jobs VALUES(?,?,?,?,?,?,?,?)
               ON CONFLICT(run_id,job_type,code,target_date) DO UPDATE SET status=excluded.status,
               error_message=excluded.error_message,updated_at=excluded.updated_at""",
            jobs,
        )
        conn.commit()
        print(f"已写入 daily_bars: {len(rows)} 行")
        print(f"已标记 ingestion_jobs: {len(jobs)} 条 (run_id={run_id})")
        print("指数:")
        import_indices(conn, target, now)
        stored = conn.execute(
            "SELECT COUNT(*) FROM daily_bars WHERE trade_date=?", (target,)
        ).fetchone()[0]
        print(f"核验: daily_bars 中 {target} 共 {stored} 行")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
