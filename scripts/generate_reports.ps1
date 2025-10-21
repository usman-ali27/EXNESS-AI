#!/usr/bin/env pwsh
# Regenerate performance dashboard and HTML report
Push-Location -Path (Split-Path -Parent $MyInvocation.MyCommand.Path)
$root = Resolve-Path ".."
Set-Location -Path $root
python perf_dashboard.py
python perf_report.py
python send_report.py
Pop-Location
