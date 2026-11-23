@echo off
setlocal
cd /d "%~dp0"
title TEKNOFEST 2026 Savasan IHA - Kontrol Merkezi

echo ========================================================
echo   TEKNOFEST 2026 SAVASAN IHA - TEK TIK KONTROL MERKEZI
echo ========================================================
echo.

set "USB_TOOLS=%~dp0..\kurulum_dosyalari"
set "UV_BIN="
if exist "%USB_TOOLS%\uv.exe" set "UV_BIN=%USB_TOOLS%\uv.exe"
if not defined UV_BIN for /f "delims=" %%I in ('where uv 2^>nul') do if not defined UV_BIN set "UV_BIN=%%I"
if not defined UV_BIN if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_BIN=%USERPROFILE%\.local\bin\uv.exe"
if not defined UV_BIN if exist "%LOCALAPPDATA%\Microsoft\WinGet\Links\uv.exe" set "UV_BIN=%LOCALAPPDATA%\Microsoft\WinGet\Links\uv.exe"
if not defined UV_BIN goto :fail_uv

set "DOCKER_BIN="
for /f "delims=" %%I in ('where docker 2^>nul') do if not defined DOCKER_BIN set "DOCKER_BIN=%%I"
if not defined DOCKER_BIN if exist "%ProgramFiles%\Docker\Docker\resources\bin\docker.exe" set "DOCKER_BIN=%ProgramFiles%\Docker\Docker\resources\bin\docker.exe"
if not defined DOCKER_BIN goto :fail_docker

echo [1/3] Docker Engine ve simulasyon imajlari kontrol ediliyor...
"%DOCKER_BIN%" info >nul 2>&1
if errorlevel 1 goto :fail_docker

"%DOCKER_BIN%" image inspect savasan-iha-sim:latest >nul 2>&1 && "%DOCKER_BIN%" image inspect savasan-iha-mock-server:latest >nul 2>&1
if not errorlevel 1 goto :images_ready

if exist "%USB_TOOLS%\savasan-iha-images.tar.gz" goto :load_offline_images
echo [2/3] Ilk kurulum tespit edildi: Docker imajlari olusturuluyor (sadece bir kez surer)...
"%DOCKER_BIN%" compose -f docker/docker-compose.yml build
if errorlevel 1 goto :fail_build
goto :after_images

:load_offline_images
echo [2/3] USB paketinden hazir Docker imajlari yukleniyor (lutfen bekleyin)...
"%DOCKER_BIN%" load -i "%USB_TOOLS%\savasan-iha-images.tar.gz"
if errorlevel 1 goto :fail_build
goto :after_images

:images_ready
echo [2/3] Docker imajlari hazir.

:after_images
if /i "%~1"=="--check" goto :check_done

curl -fsS --max-time 2 http://127.0.0.1:8080/api/health >nul 2>&1
if not errorlevel 1 goto :already_running

echo [3/3] Web YKI Kontrol Merkezi baslatiliyor: http://127.0.0.1:8080
start "" cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:8080"
"%UV_BIN%" run --python 3.12 --with fastapi --with "uvicorn[standard]" --with httpx --with pymavlink --with opencv-contrib-python-headless --with numpy uvicorn src.gcs.server:app --host 0.0.0.0 --port 8080
pause
exit /b 0

:already_running
echo [3/3] Web YKI zaten http://127.0.0.1:8080 adresinde calisiyor. Tarayici aciliyor...
start "" "http://127.0.0.1:8080"
pause
exit /b 0

:check_done
echo [CHECK OK] UV_BIN=%UV_BIN%
echo [CHECK OK] DOCKER_BIN=%DOCKER_BIN%
echo [CHECK OK] Batch CRLF ve tum kontroller basarili.
exit /b 0

:fail_uv
echo [HATA] uv bulunamadi. PowerShell icinde su komutu calistirin:
echo   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
if /i not "%~1"=="--check" pause
exit /b 1

:fail_docker
echo [UYARI] Docker Engine hazir degil. Lutfen Docker Desktop uygulamasini acip birkac saniye bekleyin.
if /i not "%~1"=="--check" pause
exit /b 1

:fail_build
echo [HATA] Docker imaj kurulumu/yuklemesi sirasinda hata olustu.
if /i not "%~1"=="--check" pause
exit /b 1
