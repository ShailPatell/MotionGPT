#!/usr/bin/env bash
# One-command local run (Linux or WSL2 Ubuntu). First run downloads roughly 5 GB and takes 20 to 35 minutes.
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -q -r requirements-local.txt
echo "Starting the server. Wait for 'model ready' and 'Running on local URL: http://127.0.0.1:7860'."
python app.py
