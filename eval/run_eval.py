"""Usage: python eval/run_eval.py raw.json [SERVER_URL]. Run the 10 HumanML3D test captions twice each on the Space; save raw results + automatic measurements."""
import csv, json, os, sys, time
import numpy as np
from gradio_client import Client

URL = sys.argv[2] if len(sys.argv) > 2 else "https://shailp-motiongpt.hf.space"
OUT = sys.argv[1]
rows = list(csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_template.csv"))))
c = Client(URL, verbose=False)
raw = []
for r in rows:
    t0 = time.time()
    g = c.predict(r["prompt"], -1, api_name="/generate")
    rtt = time.time() - t0
    raw.append({"id": r["id"], "prompt": r["prompt"], "run": r["run"], "rtt": round(rtt, 2), **g})
    print(f"{r['id']} run {r['run']}: {g['frames']} frames, {len(g['tokens'])} tokens, server {g['seconds_on_server']} s, round trip {rtt:.2f} s", flush=True)
json.dump(raw, open(OUT, "w"))
print("saved", OUT)
