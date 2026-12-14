@echo off
setlocal
cd /d "%~dp0"

rem Find a Python runtime even when only the per-user Python.org install is present.
set "PY_LAUNCHER="
set "PY_EXE="
if exist "%LOCALAPPDATA%\Programs\Python\Launcher\py.exe" set "PY_LAUNCHER=%LOCALAPPDATA%\Programs\Python\Launcher\py.exe"
if not defined PY_LAUNCHER (
  where py >nul 2>nul
  if not errorlevel 1 set "PY_LAUNCHER=py"
)
for %%V in (314 313 312 311 310) do (
  if not defined PY_EXE if exist "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe" set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe"
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating the app's private Python environment...
  if defined PY_EXE (
    "%PY_EXE%" -m venv .venv
  ) else if defined PY_LAUNCHER (
    "%PY_LAUNCHER%" -3 -m venv .venv
  ) else (
    where python >nul 2>nul
    if errorlevel 1 goto no_python
    python --version >nul 2>nul
    if errorlevel 1 goto no_python
    python -m venv .venv
  )
  if errorlevel 1 goto setup_failed
)

call ".venv\Scripts\activate.bat"
python -c "import flask, cv2, numpy, PIL" >nul 2>nul
if errorlevel 1 (
  echo Installing app dependencies. This can take a few minutes the first time...
  python -m pip install -r requirements.txt
  if errorlevel 1 goto setup_failed
)

echo Starting the local app. Keep this window open while using it.
python app.py
if errorlevel 1 goto setup_failed
goto end

:no_python
echo.
echo Python 3.10 or newer was not found.
echo Install Python from https://www.python.org/downloads/windows/ and then double-click start.bat again.
echo During installation, enable the Python Launcher or add Python to PATH.
pause
exit /b 1

:setup_failed
echo.
echo Startup failed. Read the error above, then retry start.bat.
pause
exit /b 1

:end
pause
