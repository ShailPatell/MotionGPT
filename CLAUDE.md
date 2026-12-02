# MotionGPT project: context for Claude Code

Owner: Shail Patel (solo). Course project, "generative AI saves bandwidth", deployed as client-server.
Fork: https://github.com/ShailPatell/MotionGPT. Model: MotionGPT (Jiang et al., NeurIPS 2023), upstream OpenMotionLab/MotionGPT.
The user's machine: Windows laptop, RTX 3060 (6 GB), WSL2 Ubuntu, Python 3.12. Work inside WSL (repo at ~/MotionGPT, venv at ~/mgpt).

## Where things stand
- Milestone 2 (Colab inference replication) is done: `MotionGPT_Milestone2_Colab_v2.ipynb`, `MILESTONE2.md`, `milestone2_outputs/`.
- Milestone 3 (AI as a service) is nearly done. Read `README.md` (top section) and `MILESTONE3.md`.
  - Server: `space/app.py` (Gradio API). Endpoints: generate, generate_batch, describe (motion to text), predict, inbetween, render_preview. Runs locally (`space/run_local.sh`) and on a Hugging Face ZeroGPU Space (ShailP/MotionGPT).
  - Client: `docs/index.html` (three.js, calls the API). Verified: text to motion works on the real model, locally and on the Space (old app.py).
  - NOT yet verified on the real model: describe, predict, inbetween, generate_batch (the "N takes" option). The Space still has the older app.py until the user re-uploads `space/app.py`.
  - GitHub Pages for `docs/` is not yet enabled.
- Evaluation: `eval/prompts.md` has 10 prompts taken from the HumanML3D test split (captions only); `eval/results_template.csv` is for the results. The user runs these by hand in the client.

## Facts that matter
- Output: (frames, 22 joints, 3), Y-up, 20 fps, max 196 frames. Generation samples, so runs differ.
- Silent bug: newer transformers ties lm_head to the input embeddings, but the checkpoint stores two tensors. `space/app.py` untangles them (DIAG line in the log). Without it the output is garbage and there is no error. Keep this fix.
- Patches to upstream (applied by app.py at startup): HumanML3D.py (nfeats = 263, skips the dataset), mgpt_lm.py (attention mask).
- Motion-to-text, prediction and in-between take motion TOKENS (from `generate`), not video. The paper has no video input.
- Measured once: 80 frames, JSON response 111.5 KB, same joints as float32 20.6 KB, round trip 2.88 s, server compute 0.85 s.
- The HumanML3D motion data was never built or used (needs AMASS). Only captions are used for evaluation prompts. Do not claim otherwise.
- The first server start downloads about 5 GB (Google Drive evaluator file, Flan-T5, checkpoint). Files land in `space/MotionGPT/` (gitignored). Do not commit them.
- Commits in this repo are authored as Claude (noreply@anthropic.com). Do not rewrite or force-push history unless the user asks.

## Rules from the user
- First person singular in any script or slide text (never "we").
- Do not claim things that were not done or measured.
- The user decided: no training bonus or HPC, no Colab, not asking the instructor, video/GIF upload is dropped.

## Open items
1. Run the server locally and test describe / predict / inbetween / N takes; fix whatever breaks.
2. User re-uploads `space/app.py` to the Space; test the client against it.
3. Enable GitHub Pages (branch main, folder /docs) and add the link to the README.
4. Run the 10-prompt evaluation, fill `eval/results_template.csv`.
5. Milestone 3 slides, using the measured numbers and the evaluation results (honest limitations).
6. Milestone 2 deck loose ends: PyTorch version on slide 6, slide 2 wording.
