@echo off
rem ASTRID for Windows. The first start installs what ASTRID needs (a few minutes; it needs the internet
rem once); later starts open the window directly. See README.txt.
rem The launcher's text is run as a command, so that a script policy set by an institution does not stop it.
setlocal
set "ASTRID_SUPPORT=%~dp0support"
if not exist "%ASTRID_SUPPORT%\launch.ps1" goto unzip
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$f = Join-Path $env:ASTRID_SUPPORT 'launch.ps1'; Get-ChildItem -LiteralPath $env:ASTRID_SUPPORT | Unblock-File -ErrorAction SilentlyContinue; try { $s = [scriptblock]::Create([IO.File]::ReadAllText($f)) } catch { $s = $null }; if ($s) { & $s } else { & $f }"
if errorlevel 1 goto failed
exit /b 0

:unzip
echo.
echo The folder "support" is missing next to this file. If you opened this file inside the
echo zip file, first extract the whole folder (right-click the zip file, then Extract All),
echo then start "Start ASTRID (Windows)" from the extracted folder.
echo.
pause
exit /b 1

:failed
echo.
if not defined CI pause
exit /b 1
