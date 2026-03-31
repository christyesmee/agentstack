#!/bin/bash
set -e

echo ""
echo "  Installing AgentStack Light v0.1..."
echo "  https://unitstack.io"
echo ""

# Check Python version
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3.10+ is required. Install it first."
    exit 1
fi

PYTHON_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
PYTHON_MAJOR=$(python3 -c "import sys; print(sys.version_info.major)")
PYTHON_MINOR=$(python3 -c "import sys; print(sys.version_info.minor)")

echo "  Python version: $PYTHON_VERSION"

if [ "$PYTHON_MAJOR" -lt 3 ] || { [ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -lt 10 ]; }; then
    echo ""
    echo "Error: Python 3.10+ is required (found $PYTHON_VERSION)."
    echo "  Download: https://python.org/downloads"
    exit 1
fi

# Install via pip — try several strategies in order
pip install agentstack-bench 2>/dev/null \
    || pip install agentstack-bench --break-system-packages 2>/dev/null \
    || pip install --user agentstack-bench \
    || {
        echo ""
        echo "Error: pip install failed. Try manually:"
        echo "  pip install agentstack-bench"
        exit 1
    }

echo ""
echo "  ✓ AgentStack installed successfully!"
echo ""
echo "  Run your first benchmark (no API key needed):"
echo "    agentstack run"
echo ""
echo "  Run with a self-hosted model (Ollama):"
echo "    ollama pull qwen2.5:7b"
echo "    AGENTSTACK_BASE_URL=http://localhost:11434/v1 agentstack run --live"
echo ""
echo "  Start the API server:"
echo "    agentstack serve"
echo ""
