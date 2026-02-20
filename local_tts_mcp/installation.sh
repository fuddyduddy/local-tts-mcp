#!/usr/bin/env bash
# LOCAL TTS MCP - macOS / Linux installation
# Creates a virtual environment in this folder if it does not exist, then installs the project.

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
VENV_DIR="${SCRIPT_DIR}/venv"

echo "Local TTS MCP - Installation (macOS/Linux)"
echo "Project directory: $SCRIPT_DIR"
echo ""

# Create virtual environment if it does not exist
if [ ! -d "$VENV_DIR" ]; then
  echo "Creating virtual environment in ${VENV_DIR} ..."
  python3 -m venv "$VENV_DIR"
  echo "Virtual environment created."
else
  echo "Virtual environment already exists at ${VENV_DIR}"
fi

# Activate and install
echo "Activating virtual environment and installing dependencies..."
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip
pip install -e .

echo ""
echo "Installation complete."
echo "To run the MCP server:"
echo "  source ${VENV_DIR}/bin/activate"
echo "  python -m local_tts_mcp.server"
echo "Or use the venv Python path in your Jan / MCP config:"
echo "  ${VENV_DIR}/bin/python -m local_tts_mcp.server"
echo ""
