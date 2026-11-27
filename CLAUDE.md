# MotionGPT project: context for Claude Code

Owner: Shail Patel (solo). Course: ITCS 6166 style project, "generative AI saves bandwidth", deployed as client-server.
Fork: https://github.com/ShailPatell/MotionGPT. Model: MotionGPT (Jiang et al., NeurIPS 2023), upstream OpenMotionLab/MotionGPT.

## Where things stand
- Milestone 2 done: inference in Colab (T4). Notebook `MotionGPT_Milestone2_Colab_v2.ipynb`, write-up `MILESTONE2.md`, outputs in `milestone2_outputs/`. Deck published as a Claude Slides artifact (13 slides).
- Milestone 3 (in progress): AI as a service. A cloud host runs the model, a separate GUI client calls it. Bonus: 10 pts for phone, 10 pts for training/eval (confirm with instructor if it applies).
- Chosen host: Hugging Face Space, Gradio SDK, ZeroGPU (free; GPU only while a function runs; free account gets about 5 GPU minutes a day).
- Server code is in `space/`; it is deployed and working on a ZeroGPU Space (text to motion verified). `generate_batch` and `describe` were added later and are untested on the real model. Web client is `docs/index.html` (tested only against a mock server). See MILESTONE3.md.
- User decisions: skipping the training bonus and HPC; not asking the instructor (treats the phone browser as counting); no Colab.
- Do not overwrite the repo-root `app.py`; that is the upstream demo. The Space's app.py lives in `space/`.

## Facts that matter
- Output: (frames, 22 joints, 3), Y-up, 20 fps, max 196 frames. Generation samples, so runs differ.
- Silent bug: newer transformers ties lm_head to input embeddings, but the checkpoint stores two tensors. Untie and load both (done in space/app.py). Symptom without it: 4-frame outputs, no error.
- Patches applied to upstream: HumanML3D.py (nfeats = 263, skips dataset), mgpt_lm.py (attention mask), plus the untie fix.
- Motion-to-text needs a 263-feature HumanML3D file, not joints. Plan: a "describe this motion" button on generated clips. Video upload (pose estimator -> HumanML3D features -> m2t) is a stretch goal, untested.
- Sizes: motion about 52 KB as float32, JSON text will be about 100 KB; a prompt about 50 B; tokens about 55 B. Measure real bytes and latency for the final presentation.
- HumanML3D dataset was not built (needs AMASS); do not claim it was used.

## Rules from the user
- First person singular in any script or slide text (never "we").
- Do not claim things that were not done or measured.

## Open items
- Run the Colab test, fix failures, create the Space, deploy.
- Build a separate client (web page) that calls the Space API with gradio_client / JS client, and draws joints.
- Add /describe endpoint for motion to text.
- PyTorch version placeholder on slide 6 of the deck; slide 2 wording fixes.
- Optional: Blender/SMPL mesh rendering via fit.py + render.py (needs SMPL model files).
