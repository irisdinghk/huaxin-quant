@echo off
REM 计划任务入口包装器 — 绕开 schtasks 的引号问题
REM 2026-09-17 建立
"C:\Program Files\Git\usr\bin\bash.exe" -lc "cd /d/AI/3_huaxin-quant && bash scripts/auto_run_daily.sh >> /d/AI/3_huaxin-quant/logs/bat_wrapper.log 2>&1"
