# MotionGPT project: context for Claude Code

Owner: Shail Patel (solo). Course project, "generative AI saves bandwidth", deployed as client-server.
Fork: https://github.com/ShailPatell/MotionGPT. Model: MotionGPT (Jiang et al., NeurIPS 2023), upstream OpenMotionLab/MotionGPT.
The user's machine: Windows laptop, RTX 3060 (6 GB), WSL2 Ubuntu, Python 3.12. Work inside WSL (repo at ~/MotionGPT, venv at ~/mgpt).

## Where things stand
- Milestone 2 (Colab inference replication) is done: `MotionGPT_Milestone2_Colab_v2.ipynb`, `MILESTONE2.md`, `milestone2_outputs/`.
- Milestone 3 (AI as a service) is nearly done. Read `README.md` (top section) and `MILESTONE3.md`.
  - Server: `space/app.py` (Gradio API). Endpoints: generate, generate_batch, describe (motion to text), predict, inbetween, render_preview. Runs locally (`space/run_local.sh`) and on a Hugging Face Space (ShailP/MotionGPT), switched from ZeroGPU to free CPU basic on 2026-12-02 because ZeroGPU's anonymous-visitor quota blocked the GitHub Pages client ("exceeded your ZeroGPU runs limit").
  - Client: `docs/index.html` (three.js, calls the API), live on GitHub Pages: https://shailpatell.github.io/MotionGPT/
  - Verified on the real model 2026-12-02 (scripted test, all endpoints): locally on GPU and CPU, and on the Space on CPU basic. The Space has the current `space/app.py` (incl. the inbetween token-splice fix).
- Evaluation: `eval/prompts.md` has 10 prompts taken from the HumanML3D test split (captions only); `eval/results_template.csv` is for the results. The user runs these by hand in the client.

## Facts that matter
- Output: (frames, 22 joints, 3), Y-up, 20 fps, max 196 frames. Generation samples (do_sample=True), but the model is often near-certain, so runs can be identical: "walks forward and then turns around" gave the same tokens with different seeds; "a person jumps" varied in length.
- Predict / inbetween on a motion the model generated itself usually reproduce the input (measured 2026-12-02: next-token probabilities ~1.0; jump: identical 3/3; walk-and-turn: predict differed, inbetween identical). Not a code bug: sampling works (temperature 3+ gives random tokens). The paper evaluates these tasks on real mocap, which was not used here. The client flags identical results and colours generated frames orange.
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
1. Push local commits to GitHub (WSL git has no GitHub credentials; `gh` not installed). GitHub Pages serves `docs/` from GitHub, so client changes only go live after the push.
2. Add the GitHub Pages link to README.md.
3. Check the updated client in a browser (orange generated frames, "reproduced exactly" notice, Take 1 button).
4. Run the 10-prompt evaluation, fill `eval/results_template.csv`.
5. Milestone 3 slides, using the measured numbers and the evaluation results (honest limitations).
6. Milestone 2 deck loose ends: PyTorch version on slide 6, slide 2 wording.
