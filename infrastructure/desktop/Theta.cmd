@echo off
setlocal
cd /d "%~dp0"
set "state=%LOCALAPPDATA%\Theta"
if not exist "%state%" mkdir "%state%"
set "invite=%~1"
if not defined invite set "invite=%USERPROFILE%\Downloads\theta.invite.json"
if not exist "%state%\worker.pem" (
  infer-cli.exe pair "%invite%" "%state%\worker.pem"
  if errorlevel 1 goto failed
)
powershell.exe -NoProfile -Command "$ip = [ipaddress](Read-Host 'C2 IPv4'); if ($ip.AddressFamily -ne 'InterNetwork') { exit 1 }; & .\worker-daemon.exe ($ip.ToString() + ':18444') (Join-Path $env:LOCALAPPDATA 'Theta\worker.pem'); exit $LASTEXITCODE"
if not errorlevel 1 exit /b 0
:failed
pause
exit /b 1
