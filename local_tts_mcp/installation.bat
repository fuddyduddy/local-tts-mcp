@echo off
REM MCP Kani TTS — Windows installation
REM Creates a virtual environment in this folder if it does not exist, then installs the project.

setlocal
cd /d "%~dp0"
set "SCRIPT_DIR=%~dp0"
set "VENV_DIR=%SCRIPT_DIR%venv"

echo Local TTS tts — Installation (Windows)
echo Project directory: %SCRIPT_DIR%
echo.

REM Create virtual environment if it does not exist
if not exist "%VENV_DIR%" (
  echo Creating virtual environment in %VENV_DIR% ...
  python -m venv "%VENV_DIR%"
  echo Virtual environment created.
) else (
  echo Virtual environment already exists at %VENV_DIR%
)

REM Activate and install
echo Activating virtual environment and installing dependencies...
call "%VENV_DIR%\Scripts\activate.bat"
python -m pip install --upgrade pip
pip install -e .

echo.
echo Installation complete.
echo To run the MCP server:
echo   "%VENV_DIR%\Scripts\activate.bat"
echo   python -m local_tts_mcp.server
echo Or use the venv Python path in your Jan / MCP config:
echo   "%VENV_DIR%\Scripts\python.exe" -m local_tts_mcp.server
echo.

endlocal
