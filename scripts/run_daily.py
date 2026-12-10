#!/usr/bin/env python3
"""Windows local daily entry: date, backups, logs, lock and proxy lifecycle."""
from __future__ import annotations

import argparse
import base64
import csv
import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import statistics
import struct
import subprocess
import sys
from datetime import date, datetime, time, timedelta, timezone

ROOT = Path(__file__).absolute().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.io_utils import FileLock, LockBusyError, atomic_write_json

SCREEN = ROOT.parent / "1_选股系统" / "2_前端筛选"
FIVE_POOL = SCREEN / "前端筛选_五池选股"  # 五池合并（池1 前端 + 池2 华信 + 池3/4/5 通达信公式）
TDX = Path(os.environ.get("TDX_DIR", "C:/Program Files/new_tdx")) / "vipdoc"
SHANGHAI = timezone(timedelta(hours=8))
MARKER = "完整性核验通过"


def closed_cutoff(now: datetime) -> date:
    local = now.astimezone(SHANGHAI)
    return local.date() if local.time() >= time(15) else local.date() - timedelta(days=1)


def parse_date(value: str) -> date:
    for pattern in ("%y%m%d", "%Y%m%d", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, pattern).date()
        except ValueError:
            continue
    raise ValueError("日期必须为 YYMMDD、YYYYMMDD 或 YYYY-MM-DD")


def local_sessions() -> set[date]:
    sessions = set()
    for market, code in (("sh", "600000"), ("sh", "600036"), ("sz", "000001")):
        path = TDX / market / "lday" / f"{market}{code}.day"
        if not path.exists():
            continue
        raw = path.read_bytes()
        for offset in range(0, len(raw) - 31, 32):
            value = struct.unpack_from("<I", raw, offset)[0]
            try:
                sessions.add(datetime.strptime(str(value), "%Y%m%d").date())
            except ValueError:
                continue
    return sessions


def network_sessions() -> set[date]:
    from scripts.data.tdx_client import ModernTDXQuotes, server_candidates
    failures = []
    for node in server_candidates()[:5]:
        client = None
        try:
            client = ModernTDXQuotes(node, timeout=6)
            frame = client.bars(symbol="000001", frequency=9, offset=60)
            if frame is None or frame.empty:
                raise RuntimeError("交易日探测无行情")
            return {date(int(row.year), int(row.month), int(row.day))
                    for row in frame.itertuples()}
        except Exception as exc:
            failures.append(str(exc))
        finally:
            if client is not None:
                client.close()
    raise RuntimeError("无法确认最新交易日：" + "; ".join(failures))


def resolve_target(value: str | None, now: datetime, *, offline: bool) -> date:
    cutoff = closed_cutoff(now)
    known = local_sessions()
    if value:
        target = parse_date(value)
        if target > cutoff:
            raise ValueError(f"目标日尚未收盘（截止 {cutoff}）")
        if target not in known and not offline:
            known |= network_sessions()
        if target not in known:
            raise ValueError("目标日期没有交易日证据；请先补齐本地日线或检查日期")
        return target
    sessions = known if offline else network_sessions()
    eligible = [item for item in sessions if item <= cutoff]
    if not eligible:
        raise ValueError("没有可用的已收盘交易日")
    return max(eligible)


def read_pool(path: Path) -> int:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not ({"code", "股票代码"} & set(reader.fieldnames)):
            raise ValueError(f"pool 缺少代码列：{path}")
        rows = list(reader)
    codes = [str(row.get("code", row.get("股票代码", ""))).strip().removeprefix('="').removesuffix('"') for row in rows]
    if any(len(code) != 6 or not code.isdigit() for code in codes) or len(set(codes)) != len(codes):
        raise ValueError(f"pool 代码无效或重复：{path}")
    return len(rows)


def validate_pool(path: Path, target: date) -> int:
    count = read_pool(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            stamp = row.get("入选日期")
            if stamp and parse_date(stamp) != target:
                raise ValueError(f"pool 内容日期与目标日不一致：{stamp}")
    history = []
    for previous in sorted(path.parent.glob("pool_*.csv"), reverse=True):
        try:
            historical_date = parse_date(previous.stem.removeprefix("pool_"))
            if historical_date >= target:
                continue
            size = read_pool(previous)
            if size:
                history.append(size)
            if len(history) == 5:
                break
        except (ValueError, OSError, UnicodeError):
            continue
    # Preserve the existing lower median and 30% guard.
    threshold = max(3, int(statistics.median_low(history) * 0.3)) if history else 3
    if count < threshold:
        raise ValueError(f"pool 仅 {count} 条，低于门禁 {threshold}（历史 {history}）")
    return count


class Runner:
    def __init__(self, target: date):
        self.target = target
        self.yy = target.strftime("%y%m%d")
        self.run_id = datetime.now(SHANGHAI).strftime("%Y%m%d-%H%M%S-%f")
        self.backup = ROOT / ".tmp" / "backups" / f"daily-{self.yy}-{self.run_id}"
        self.summary = ROOT / ".tmp" / "run_daily" / f"{self.yy}.json"
        self.auto_log = ROOT / "logs" / f"auto_run_{self.yy}.log"
        self.daily_log = ROOT / "logs" / f"daily_{self.yy}.log"
        self.state = {"date": self.yy, "run_id": self.run_id, "status": "running",
                      "pid": os.getpid(), "backup": str(self.backup),
                      "log": str(self.auto_log), "daily_log": str(self.daily_log)}

    def update(self, **fields):
        self.state.update(fields, updated_at=datetime.now(SHANGHAI).isoformat())
        atomic_write_json(self.summary, self.state)

    def log(self, message):
        print(message, flush=True)
        self.auto_log.parent.mkdir(parents=True, exist_ok=True)
        with self.auto_log.open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")

    def notify_failure(self):
        if os.name != "nt":
            return
        script = """Add-Type -AssemblyName System.Windows.Forms
$icon = New-Object System.Windows.Forms.NotifyIcon
$icon.Icon = [System.Drawing.SystemIcons]::Warning
$icon.Visible = $true
$icon.ShowBalloonTip(30000, 'Huaxin daily FAILED', 'Check huaxin logs and .tmp/run_daily status.', [System.Windows.Forms.ToolTipIcon]::Warning)
Start-Sleep -Seconds 25
$icon.Dispose()
"""
        encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
        try:
            subprocess.Popen(["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-EncodedCommand", encoded],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             creationflags=subprocess.CREATE_NO_WINDOW)
        except OSError as exc:
            self.log(f"WARN: 无法显示失败通知：{exc}")

    def copy(self, source: Path, relative: Path):
        if not source.exists():
            return
        destination = self.backup / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, destination, dirs_exist_ok=True)
        else:
            shutil.copy2(source, destination)

    def prepare_backup(self):
        self.backup.mkdir(parents=True)
        # Always snapshot databases with SQLite's consistent backup API (including WAL).
        for relative in ("cache/market_data/market_data.sqlite", "cache/strategy/strategy_data.sqlite"):
            source = ROOT / relative
            if source.exists():
                destination = self.backup / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                with sqlite3.connect(source.as_uri() + "?mode=ro", uri=True) as src:
                    with sqlite3.connect(destination) as dst:
                        src.backup(dst)
        for relative in ("bloom/state", "cache/market_data/corporate_actions", "dashboard/data/index.js"):
            self.copy(ROOT / relative, Path(relative))
        for directory in ("pool", "quant", "market", "signal_plan", "capital", "backtest", "reports", "dashboard/data", "cache/quant_runs"):
            for path in (ROOT / directory).rglob(f"*{self.yy}*"):
                if path.is_file():
                    self.copy(path, path.relative_to(ROOT))
        for path in (self.summary, self.daily_log, ROOT / ".tmp" / f"daily_progress_{self.yy}.json"):
            self.copy(path, path.relative_to(ROOT))
        self.copy(SCREEN / "pool" / f"pool_{self.yy}.csv", Path("screen_pool") / f"pool_{self.yy}.csv")
        self.log(f"备份完成：{self.backup}")

    def backup_day_files(self):
        from scripts.sync_tdx_day import scan_local_codes, _day_path
        codes, _, _ = scan_local_codes()
        target = int(self.target.strftime("%Y%m%d"))
        # Match sync_tdx_day's current no-write branch.
        if codes and max(codes.values()) >= target:
            return
        for code, latest in codes.items():
            if latest < target:
                path = _day_path(code)
                self.copy(path, Path("vipdoc") / path.parent.parent.name / "lday" / path.name)

    def build_merged_pool(self):
        """五池流水线：池1(已算) + 池2 华信现跑 + 池3/4/5 Python 现算 → 合并池。

        合并池写到 pool/pool_YYMMDD.csv，供 daily.py 的 quant 消费。
        返回合并池行数（validate_pool 门禁后）。
        """
        pool = SCREEN / "pool" / f"pool_{self.yy}.csv"
        if not pool.exists():
            self.run([sys.executable, "01-screen1.py", "--as-of", self.yy, "--output", str(pool)],
                     cwd=SCREEN)
        self.update(stage="pool2")
        self.run([sys.executable, "scripts/run_pool.py",
                  "--date", self.target.strftime("%Y-%m-%d"), "--force-refresh"])
        self.update(stage="pool345")
        merged = ROOT / "pool" / f"pool_{self.yy}.csv"
        self.run([sys.executable, str(FIVE_POOL / "run_pools.py"),
                  "--date", self.target.strftime("%Y-%m-%d"), "--auto",
                  "--merged-out", str(merged)], cwd=FIVE_POOL)
        return self.validate_merged(merged, self.target)

    @staticmethod
    def validate_merged(path, target):
        """合并池门禁：代码有效不重复 + 历史中位数门禁（复用 validate_pool）+ 交易日期核对。"""
        count = validate_pool(path, target)
        expected = path.stem.removeprefix("pool_")
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                stamp = row.get("交易日期")
                if stamp and parse_date(stamp).strftime("%y%m%d") != expected:
                    raise ValueError(f"合并池内容日期与目标日不一致：{stamp}")
        return count

    def run(self, arguments, *, cwd=ROOT, daily=False):
        self.log("执行：" + subprocess.list2cmdline([str(arg) for arg in arguments]))
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", PYTHONUTF8="1")
        child = subprocess.Popen([str(arg) for arg in arguments], cwd=cwd, env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            with self.auto_log.open("a", encoding="utf-8") as auto:
                sink = self.daily_log.open("w", encoding="utf-8") if daily else None
                try:
                    for raw in iter(child.stdout.readline, b""):
                        line = raw.decode("utf-8", errors="replace")
                        print(line, end="", flush=True)
                        auto.write(line)
                        auto.flush()
                        if sink:
                            sink.write(line)
                            sink.flush()
                finally:
                    if sink:
                        sink.close()
            if child.wait() != 0:
                raise RuntimeError(f"子进程失败（{child.returncode}）：{arguments[1]}")
        except BaseException:
            if child.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                else:
                    child.terminate()
                child.wait(timeout=30)
            raise
        finally:
            child.stdout.close()

    def verify(self):
        progress = json.loads((ROOT / ".tmp" / f"daily_progress_{self.yy}.json").read_text(encoding="utf-8"))
        text = self.daily_log.read_text(encoding="utf-8")
        if f"完整性核验通过：{self.yy}" not in text:
            raise RuntimeError("当前 daily 日志缺少目标日完整性核验标记")
        if (progress.get("date") != self.yy or progress.get("status") not in ("done", "degraded")
                or progress.get("steps", {}).get("verify", {}).get("status") != "done"):
            raise RuntimeError("同日进度终态或 verify 不通过")
        if not str(progress.get("started_at", "")) >= self.state["daily_started_at"]:
            raise RuntimeError("进度文件属于旧运行")
        return progress["status"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--open-dashboard", action="store_true")
    args = parser.parse_args(argv)
    now = datetime.now(SHANGHAI)
    if args.status:
        if not args.date:
            parser.error("--status 必须提供 --date")
        yy = parse_date(args.date).strftime("%y%m%d")
        for path in (ROOT / ".tmp" / "run_daily" / f"{yy}.json", ROOT / ".tmp" / f"daily_progress_{yy}.json"):
            print(path)
            print(path.read_text(encoding="utf-8") if path.exists() else "暂无记录")
        return 0
    if args.dry_run:
        target = resolve_target(args.date, now, offline=True)
        print(json.dumps({"mode": "offline-preview", "date": str(target), "cutoff": str(closed_cutoff(now)),
                          "python": sys.executable, "root": str(ROOT), "screen": str(SCREEN),
                          "stages": ["backup", "sync", "screen --as-of", "pool guard", "corporate actions", "daily --date", "verify", "restore"]}, ensure_ascii=False, indent=2))
        return 0
    runner = None
    saved_proxy = False
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    with FileLock(ROOT / ".tmp" / "locks" / "run_daily.lock", blocking=False, purpose="local-daily-entry"):
        preparation_lock = FileLock(ROOT / ".tmp" / "locks" / "daily.lock", blocking=False, purpose="local-daily-preparation")
        preparation_lock.acquire()
        try:
            # Date discovery needs domestic routing, before any market request.
            saved_proxy = True
            subprocess.run([sys.executable, "scripts/clash_mode.py", "save"], cwd=ROOT, check=True)
            target = resolve_target(args.date, now, offline=False)
            runner = Runner(target)
            runner.prepare_backup()
            runner.update(stage="sync")
            runner.backup_day_files()
            runner.run([sys.executable, "scripts/sync_tdx_day.py", "--date", target.strftime("%Y%m%d")])
            runner.update(stage="pools")
            count = runner.build_merged_pool()
            runner.update(stage="corporate_actions", pool_rows=count)
            runner.run([sys.executable, "scripts/refresh_corporate_actions.py", "--all-market", "--date", str(target)])
            runner.update(stage="daily", daily_started_at=datetime.now().isoformat())
            preparation_lock.release()
            runner.run([sys.executable, "scripts/daily.py", "--skip-pool", "--date", runner.yy, "--no-browser"], daily=True)
            status = runner.verify()
            runner.update(stage="verified", pipeline_status=status)
            runner.log(f"流水线 {status}，完整性核验通过：{runner.yy}")
            if args.open_dashboard:
                import webbrowser
                webbrowser.open((ROOT / "dashboard" / "index.html").as_uri())
        except BaseException as exc:
            if runner:
                runner.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
                runner.log(f"FAILED: {exc}")
                runner.notify_failure()
            raise
        finally:
            try:
                if saved_proxy:
                    if runner:
                        runner.run([sys.executable, "scripts/clash_mode.py", "restore"])
                    else:
                        subprocess.run([sys.executable, "scripts/clash_mode.py", "restore"], cwd=ROOT, check=True)
                    if (ROOT / ".tmp" / "clash_mode_state.json").exists():
                        if runner:
                            runner.update(status="failed", proxy_restored=False, error="代理恢复未完成")
                            runner.notify_failure()
                        raise RuntimeError("代理状态文件仍存在，恢复未完成，请检查 Clash")
                    if runner:
                        runner.update(proxy_restored=True)
            except BaseException as exc:
                if runner:
                    runner.update(status="failed", proxy_restored=False,
                                  error=f"{runner.state.get('error', '')}; 代理恢复失败：{exc}")
                    runner.notify_failure()
                raise
            finally:
                preparation_lock.release()
        if runner:
            runner.update(status=runner.state["pipeline_status"], stage="done")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("运行中断；已尝试停止子进程并恢复代理", file=sys.stderr)
        sys.exit(130)
    except (ValueError, RuntimeError, OSError, LockBusyError, subprocess.SubprocessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
