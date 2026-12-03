# Milestone 3: MotionGPT as a service

A text prompt goes to a server that runs MotionGPT. The server returns a motion, and a separate web page draws it.

```
 browser (docs/index.html, three.js)  --HTTPS-->  Hugging Face Space (space/app.py, Gradio API, free CPU)
   prompt text (about 60 B)                         MotionGPT checkpoint (Flan-T5-base + VQ-VAE)
   draws joints locally            <--JSON--        joints (22 x 3 per frame) + motion tokens
```

## Pieces
| Path | What it is |
|---|---|
| `space/app.py` | Server. Clones the authors' repo, applies three fixes, downloads weights, loads the model, exposes the API. |
| `space/requirements.txt`, `space/README.md` | Space dependencies and settings (Gradio SDK, Python 3.12). |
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
1. New Space: Gradio SDK, Blank template, free CPU basic hardware. (I started on ZeroGPU, but visitors who are not logged in get a very small allowance, so the web page failed for them.)
2. Upload `space/app.py`, `space/requirements.txt`, `space/README.md`, `space/render_motion.py` to the Space.
3. Wait for the build. The first start downloads about 5 GB of weights and files.

## Run the server on your own computer
```
cd space
./run_local.sh
```
This starts the server on port 7860 and the web page on port 8000. See the top of `README.md` for the full steps and troubleshooting.

## Run the web page
It is one file, so any static host works (GitHub Pages: Settings, Pages, branch `main`, folder `/docs`). Locally, `run_local.sh` already serves it at `http://localhost:8000/?server=http://127.0.0.1:7860`. To point it at another server, open "Server settings" and paste the address.

## What was changed in the authors' code
1. `mGPT/data/HumanML3D.py`: set the feature count (263) directly, so the full HumanML3D dataset is not needed to run inference.
2. `mGPT/archs/mgpt_lm.py`: pass the attention mask to `generate`.
3. Weights: newer `transformers` ties the output layer to the input embeddings, but this checkpoint stores two different tensors. `app.py` untangles them and loads both. Without this the model outputs 4-frame noise and raises no error.

## Limits
These are measured or observed, and the numbers are in `MILESTONE3_FINDINGS.md`.
- The model is the authors' pretrained checkpoint. I did no training and did not build the HumanML3D motion data, so the evaluation uses its captions only.
- It handles common whole-body actions well and is weaker on speed and floor poses (for example "runs forward and then stops", kneeling). Output is sampled, so repeated runs differ.
- On motions the model generated itself, `predict` and `inbetween` mostly return the same motion. I did not test them on real motion capture.
- The server sends joints as JSON text (about 127 KB at the median). The motion as tokens would be about 47 bytes, but the web page does not decode tokens itself, so that saving is not realized.
- The free Space sleeps when idle and handles one request at a time.
- `inbetween` re-decodes the given motion from its tokens, so the first and last quarter are the model's reconstruction of the input, not the exact original.
