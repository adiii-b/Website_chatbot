@echo off
echo.
echo Starting chatbot services...
echo.

:: --- Qdrant via Docker ---
echo [1/2] Qdrant...
docker info >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Docker is not running. Open Docker Desktop first, then run this script again.
    pause
    exit /b 1
)

docker inspect qdrant-chatbot >nul 2>&1
if %errorlevel% == 0 (
    docker start qdrant-chatbot >nul 2>&1
    echo Container restarted, data preserved.
) else (
    docker run -d --name qdrant-chatbot -p 6333:6333 -v qdrant-chatbot-storage:/qdrant/storage qdrant/qdrant >nul 2>&1
    echo New container created with persistent volume.
)

echo Waiting for Qdrant...
:wait_qdrant
curl -s http://127.0.0.1:6333/healthz >nul 2>&1
if %errorlevel% neq 0 (
    ping -n 2 127.0.0.1 >nul 2>&1
    goto wait_qdrant
)
echo Qdrant ready.

:: --- Flask app ---
echo [2/2] Starting Flask app...
echo.
echo App running at: http://127.0.0.1:5000
echo Press Ctrl+C to stop.
echo.

call venv\Scripts\activate.bat
python app.py
