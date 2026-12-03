#!/usr/bin/env bash
# Starts the MotionGPT server and the web page on your own computer (Linux, or Windows through WSL2 Ubuntu).
# The first run downloads about 5 GB and takes 20 to 35 minutes. Later runs start in under a minute.
set -e
cd "$(dirname "$0")"

if ! command -v python3 >/dev/null || ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
  echo "Python 3.10 or newer is needed. On Ubuntu: sudo apt install python3 python3-venv"; exit 1
fi
for tool in git tar; do
  command -v "$tool" >/dev/null || { echo "Please install $tool first (sudo apt install $tool)"; exit 1; }
done

[ -d .venv ] || python3 -m venv .venv || { echo "Run: sudo apt install python3-venv  and try again"; exit 1; }
source .venv/bin/activate
pip install -q -r requirements-local.txt

# The web page is served from the docs folder on port 8000.
python3 -m http.server 8000 --directory ../docs >/dev/null 2>&1 &
PAGE_PID=$!
trap 'kill $PAGE_PID 2>/dev/null' EXIT

echo
echo "Starting the server. When you see 'model ready', open this address in your browser:"
echo "    http://localhost:8000/?server=http://127.0.0.1:7860"
echo
python app.py
