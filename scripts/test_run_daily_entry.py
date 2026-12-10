"""Offline boundary checks for the local entry; no market requests or production writes."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import unittest
from datetime import date, datetime
from unittest.mock import patch

from scripts import run_daily as entry
from scripts.io_utils import FileLock

ARTIFACTS = entry.ROOT / ".tmp" / "daily_entry_tests" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")


class EntryTests(unittest.TestCase):
    def setUp(self):
        self.root = ARTIFACTS / self._testMethodName
        self.root.mkdir(parents=True)

    def test_closed_date_across_midnight_weekend_holiday(self):
        sessions = {date(2026, 11, 12), date(2026, 11, 13)}
        with patch.object(entry, "local_sessions", return_value=sessions), patch.object(entry, "network_sessions", return_value=sessions):
            for value in ("2026-11-13T14:59:00+08:00",):
                self.assertEqual(entry.resolve_target(None, datetime.fromisoformat(value), offline=False), date(2026, 11, 12))
            for value in ("2026-11-13T15:00:00+08:00", "2026-11-14T00:01:00+08:00", "2026-11-16T09:35:00+08:00"):
                self.assertEqual(entry.resolve_target(None, datetime.fromisoformat(value), offline=False), date(2026, 11, 13))

    def test_future_and_non_session_rejected(self):
        now = datetime.fromisoformat("2026-11-16T12:00:00+08:00")
        with patch.object(entry, "local_sessions", return_value={date(2026, 11, 13)}):
            for value in ("261116", "261114"):
                with self.assertRaises(ValueError):
                    entry.resolve_target(value, now, offline=True)

    def test_offline_preview_never_requests_network(self):
        with patch.object(entry, "local_sessions", return_value={date(2026, 11, 13)}), patch.object(entry, "network_sessions", side_effect=AssertionError("network")):
            self.assertEqual(entry.main(["--dry-run", "--date", "261113"]), 0)

    def test_chinese_pool_and_history_guard_excludes_future(self):
        pool = self.root / "pool_261113.csv"
        pool.write_text('股票代码,入选日期\n="000001",261113\n="000002",261113\n="000003",261113\n', encoding="utf-8-sig")
        (self.root / "pool_261116.csv").write_text("invalid", encoding="utf-8")
        self.assertEqual(entry.validate_pool(pool, date(2026, 11, 13)), 3)
        pool.write_text('股票代码,入选日期\n="000001",261112\n', encoding="utf-8-sig")
        with self.assertRaises(ValueError):
            entry.validate_pool(pool, date(2026, 11, 13))

    def test_duplicate_and_empty_pool_rejected(self):
        pool = self.root / "pool_261113.csv"
        for text in ("code\n", "code\n000001\n000001\n000002\n"):
            pool.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                entry.validate_pool(pool, date(2026, 11, 13))

    def test_lock_rejects_another_process_and_recovers_after_exit(self):
        path = self.root / "daily.lock"
        code = "from scripts.io_utils import FileLock; import sys; lock=FileLock(sys.argv[1], blocking=False); lock.acquire(); print('ACQUIRED'); lock.release()"
        with FileLock(path, blocking=False):
            result = subprocess.run([sys.executable, "-c", code, str(path)], cwd=entry.ROOT, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
        result = subprocess.run([sys.executable, "-c", code, str(path)], cwd=entry.ROOT, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))

    def test_failed_child_cannot_reuse_previous_log_marker(self):
        with patch.object(entry, "ROOT", self.root):
            runner = entry.Runner(date(2026, 11, 13))
            runner.daily_log.parent.mkdir(parents=True)
            runner.daily_log.write_text("完整性核验通过：261113", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                runner.run([sys.executable, "-c", "print('failed'); raise SystemExit(2)"], cwd=self.root, daily=True)
            self.assertNotIn(entry.MARKER, runner.daily_log.read_text(encoding="utf-8"))

    def test_verified_output_requires_current_progress(self):
        with patch.object(entry, "ROOT", self.root):
            runner = entry.Runner(date(2026, 11, 13))
            runner.daily_log.parent.mkdir(parents=True)
            runner.daily_log.write_text("完整性核验通过：261113", encoding="utf-8")
            progress = self.root / ".tmp" / "daily_progress_261113.json"
            progress.parent.mkdir(parents=True)
            payload = {"date": "261113", "status": "done", "started_at": "2026-11-15T10:00:00", "steps": {"verify": {"status": "done"}}}
            runner.state["daily_started_at"] = "2026-11-15T09:59:00"
            progress.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(runner.verify(), "done")
            runner.state["daily_started_at"] = "2026-11-15T10:01:00"
            with self.assertRaises(RuntimeError):
                runner.verify()

    def test_backup_includes_wal_and_preserves_source(self):
        with patch.object(entry, "ROOT", self.root), patch.object(entry, "SCREEN", self.root / "screen"):
            source = self.root / "cache" / "market_data" / "market_data.sqlite"
            source.parent.mkdir(parents=True)
            with sqlite3.connect(source) as db:
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("CREATE TABLE sample(value)")
                db.execute("INSERT INTO sample VALUES (42)")
                db.commit()
                runner = entry.Runner(date(2026, 11, 13))
                runner.prepare_backup()
                with sqlite3.connect(runner.backup / source.relative_to(self.root)) as copied:
                    self.assertEqual(copied.execute("SELECT value FROM sample").fetchone(), (42,))
                self.assertEqual(db.execute("SELECT value FROM sample").fetchone(), (42,))

    def test_orchestration_success_failure_and_interrupt_restore_proxy(self):
        for scenario in ("done", "failed", "interrupted", "restore_failed"):
            root = self.root / scenario
            root.mkdir()
            screen = root / "screen"
            (screen / "pool").mkdir(parents=True)
            (screen / "pool" / "pool_261113.csv").write_text("code\n000001\n000002\n000003\n", encoding="utf-8")
            commands = []

            def build_merged_pool(self_runner):
                return 3

            def run(runner, arguments, **kwargs):
                commands.append(arguments)
                if arguments[-1] == "restore" and scenario == "restore_failed":
                    raise RuntimeError("injected restore failure")
                if "scripts/daily.py" in arguments:
                    if scenario == "failed":
                        raise RuntimeError("injected failure")
                    if scenario == "interrupted":
                        raise KeyboardInterrupt()

            with patch.object(entry, "ROOT", root), patch.object(entry, "SCREEN", screen), patch.object(entry, "resolve_target", return_value=date(2026, 11, 13)), patch.object(entry.subprocess, "run") as direct, patch.object(entry.Runner, "run", new=run), patch.object(entry.Runner, "backup_day_files"), patch.object(entry.Runner, "verify", return_value="done"), patch.object(entry.Runner, "notify_failure"), patch.object(entry.Runner, "build_merged_pool", return_value=3):
                if scenario == "done":
                    self.assertEqual(entry.main(["--date", "261113"]), 0)
                else:
                    with self.assertRaises(KeyboardInterrupt if scenario == "interrupted" else RuntimeError):
                        entry.main(["--date", "261113"])
                summary = json.loads((root / ".tmp" / "run_daily" / "261113.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["status"], "failed" if scenario == "restore_failed" else scenario)
                self.assertEqual(summary["proxy_restored"], scenario != "restore_failed")
                self.assertEqual(direct.call_args_list[0].args[0][-1], "save")
                self.assertEqual(commands[-1][-1], "restore")
                self.assertTrue(any("--date" in command and "261113" in command for command in commands))


if __name__ == "__main__":
    unittest.main()
