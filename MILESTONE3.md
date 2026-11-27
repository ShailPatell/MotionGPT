# Milestone 3: MotionGPT as a service

A text prompt goes to a server that runs MotionGPT. The server returns a motion, and a separate web page draws it.

```
 browser (docs/index.html, three.js)  --HTTPS-->  Hugging Face Space (space/app.py, Gradio API, ZeroGPU)
   prompt text (about 60 B)                         MotionGPT checkpoint (Flan-T5-base + VQ-VAE)
   draws joints locally            <--JSON--        joints (22 x 3 per frame) + motion tokens
```

## Pieces
| Path | What it is |
|---|---|
| `space/app.py` | Server. Clones the authors' repo, applies three fixes, downloads weights, loads the model, exposes the API. |
| `space/requirements.txt`, `space/README.md` | Space dependencies and settings (Gradio SDK, ZeroGPU, Python 3.12). |
| `space/render_motion.py` | Server-side preview GIF (matplotlib). Only used by the Space's own page. |
| `docs/index.html` | The client. One file, no build step. Draws the skeleton with three.js and shows the measured bytes and latency. |

## API (Gradio HTTP, also usable with `gradio_client`)
| Endpoint | Input | Output |
|---|---|---|
| `generate` | `prompt`, `seed` (-1 for random) | `{prompt, fps, frames, tokens, joints}` |
| `generate_batch` | `prompt`, `n` (1 to 4) | list of the above, one per sample |
| `describe` | `tokens` (ids from `generate`) | caption string (motion to text) |
| `predict` | `tokens` | same dict, plus `given` frame ranges. Keeps the first fifth of the motion, the model writes the rest. |
| `inbetween` | `tokens` | same dict, plus `given`. Keeps the first and last quarter, the model fills the middle. |

`joints` is `[frame][22][3]`, Y-up, metres, 20 fps. `tokens` is the same motion as about 50 integers from the VQ-VAE codebook (0 to 511).

## Deploy the server (Hugging Face Space)
1. New Space: Gradio SDK, Blank template, ZeroGPU hardware.
2. Upload `space/app.py`, `space/requirements.txt`, `space/README.md`, `space/render_motion.py` to the Space.
3. Wait for the build. The first start downloads about 3 GB of weights and files.

## Run the server on your own GPU instead
```
cd space
python3 -m venv ~/mgpt && source ~/mgpt/bin/activate
pip install -r requirements.txt gradio
python app.py            # serves http://127.0.0.1:7860
```
On Windows use WSL2 (Ubuntu). The bootstrap uses bash, git and tar.

## Run the client
Serve `docs/` from any static host (GitHub Pages: Settings, Pages, branch `main`, folder `/docs`) or locally:
```
cd docs && python3 -m http.server 8000     # then open http://localhost:8000
```
Open "Server settings" and paste the Space URL (or `http://127.0.0.1:7860` for a local server), click Test connection, then Generate.

## What was changed in the authors' code
1. `mGPT/data/HumanML3D.py`: set the feature count (263) directly, so the full HumanML3D dataset is not needed to run inference.
2. `mGPT/archs/mgpt_lm.py`: pass the attention mask to `generate`.
3. Weights: newer `transformers` ties the output layer to the input embeddings, but this checkpoint stores two different tensors. `app.py` untangles them and loads both. Without this the model outputs 4-frame noise and raises no error.

## Limits (measured or observed, not assumed)
- The model is the authors' pretrained checkpoint, trained on HumanML3D. I did not download or use the dataset.
- It handles common whole-body actions well and is weak on rare or floor poses (for example kneeling on one knee gave a crouch). Output is sampled, so repeated runs differ.
- Free ZeroGPU accounts get a few GPU minutes a day.
- `describe`, `predict`, `inbetween` and `generate_batch` were added after the first deployment. They follow the authors' own code paths (`demo.py` and `mgpt_lm.py`) but I have only tested the client against a mock server, not these endpoints on the real model.
- `inbetween` re-decodes the given motion from its tokens, so the first and last quarter are the model's reconstruction of the input, not the exact original.
