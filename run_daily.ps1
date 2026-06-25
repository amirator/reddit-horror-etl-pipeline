# Daily Horror Video Generator — double-click or schedule this
Set-Location $PSScriptRoot
python run_daily.py @args
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "`nDone! Check output\$((Get-Date).ToString('yyyy-MM-dd'))\ for your video." -ForegroundColor Green