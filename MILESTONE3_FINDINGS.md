# Milestone 3 findings: evaluation, measurements, limitations, problems

Source material for the Milestone 3 slides. Everything below was measured or observed on 2026-12-02 unless marked
otherwise. Notes for whoever turns this into slides:
- Write slide text in first person singular ("I", never "we").
- Do not claim anything that is not in this file as measured or done. Section 7 lists what was NOT done.
- `MILESTONE3.md` "Limits" is outdated: it says describe / predict / inbetween / generate_batch were only tested
  against a mock server, that the Space is on ZeroGPU, and that "output is sampled, so repeated runs differ". This file
  supersedes those points.

## 1. What the system is
- **Model:** MotionGPT (Jiang et al., NeurIPS 2023). I used the authors' pretrained checkpoint (Flan-T5-base language model plus
  VQ-VAE motion tokenizer) with no training.
- **Server:** `space/app.py`, a Gradio API on a Hugging Face Space (ShailP/MotionGPT).
  - Endpoints: generate (text to motion), generate_batch (N takes), describe (motion to text), predict (continue a
    motion), inbetween (fill the middle), render_preview.
  - Hardware: **free CPU basic** (2 vCPU, 16 GB). It was ZeroGPU until 2026-12-02; see problem 4.
- **Client:** `docs/index.html`, a three.js page that only sends text or token ids and draws the returned joints.
  Hosted on GitHub Pages: https://shailpatell.github.io/MotionGPT/
- **Output:** 22 joints x 3 coordinates per frame, 20 fps, at most 196 frames (9.8 s). 1 motion token = 4 frames.
  Token ids range from 0 to 511.

## 2. Evaluation: 10 HumanML3D test captions, 2 runs each (20 motions)
**Method:**
- Prompts are captions copied verbatim from the HumanML3D test split (`eval/prompts.md`). I used only the text; the
  motion data was never built.
- Each prompt ran twice on the deployed Space (CPU basic) through the API.
- **Who judged, and how:** each run was scored by comparing the caption with automatic measurements on the returned
  joints: root path, turning angle, foot height, wrist height relative to the head, knee and hip height, and speed.
  - It also checked the 7 borderline runs on rendered keyframes.
  - No human has watched the 20 runs yet, and nobody did a blind comparison.
  - Left/right check: walking runs moved in the direction the body faces (cosine 0.99 and 1.00), so left and right are
    labelled the right way round.
- Results with per-run notes: `eval/results.csv`. Scripts: `eval/run_eval.py` and `eval/measure.py`.

**Results** (yes / partly / no):

| # | Prompt | Level | Run 1 | Run 2 | What happened |
|---|---|---|---|---|---|
| 1 | a person walks forward. | easy | yes | yes | 2.0 m and 2.3 m straight ahead |
| 2 | a man walks forward and then turns around and walks in the opposite direction. | easy | yes | yes | Turned 210 and 201 degrees, walked out and back |
| 3 | a person jumps up and down once. | easy | yes | partly | Run 1: one 35 cm jump. Run 2: two hops of about 20 cm |
| 4 | a person waves with his right hand. | easy | yes | yes | Right wrist to about head height, left arm down. **Both runs identical** (same 10 tokens) |
| 5 | a person is doing jumping jacks. | medium | partly | partly | Arms go overhead 3 and 2 times, legs barely open |
| 6 | a man walks in a circle. | medium | yes | yes | Turned 362 and 346 degrees, ended 0.06 m and 0.18 m from the start |
| 7 | a person runs forward and then stops | medium | partly | no | Run 1: walks (peak 1.4 m/s), then stops. Run 2: barely moves (0.43 m) |
| 8 | someone execures a roundhouse kick with their left foot. | medium | yes | yes | Left ankle up to 1.00 m and 1.55 m, right foot stays down. Roundhouse shape not checked |
| 9 | a man kneels down then stands back up. | hard | yes | no | Run 1: knee to 0.12 m, then stands up. Run 2: no kneel, hands to head instead |
| 10 | a person sits down on the ground in lotus position then gets back up. | hard | partly | yes | Run 1: deep squat (hips 0.40 m), not on the ground. Run 2: sits on the ground cross-legged, then stands |

**Totals:**

| Group | Runs | Yes | Partly | No |
|---|---|---|---|---|
| All | 20 | 13 | 5 | 2 |
| Easy | 8 | 7 | 1 | 0 |
| Medium | 8 | 4 | 3 | 1 |
| Hard | 4 | 2 | 1 | 1 |

**What the results show:**
- Locomotion (walk, turn, circle) and single-limb actions (wave, kick) worked in every run.
- Failures and partial matches were in:
  - Speed ("runs" came out as walking).
  - Counts ("once" became two hops).
  - Coordinated whole-body patterns (jumping jacks).
  - Floor-level poses (kneel and lotus each worked in only 1 of 2 runs).

## 3. Timing (measured)
**Deployed Space, CPU basic, 20 evaluation runs:**

| | Min | Median | Mean | Max |
|---|---|---|---|---|
| Server compute | 0.87 s | 1.52 s | 1.68 s | 2.55 s |
| Round trip, measured from my laptop | 1.21 s | 1.88 s | 2.14 s | 3.32 s |

- Motion length was 40–196 frames (median 94). Longer motions take longer to generate.
- The median network and queue overhead (round trip minus server time) was 0.39 s.

**Other endpoints on the Space (CPU basic), one run each:**

| Endpoint | Server compute | Round trip |
|---|---|---|
| generate, 116 frames | 1.92 s | 2.27 s |
| describe | – | 1.48 s |
| predict | 3.42 s | 4.08 s |
| inbetween | 1.63 s | 2.04 s |
| generate_batch, n=2 | 1.67 s + 4.98 s | 7.04 s |

**Local GPU** (laptop RTX 3060 6 GB, WSL2):
- Model load: 25–32 s. About 1.5 GB of GPU memory in use after loading.
- The first generate after startup took 8.3–8.7 s (warm-up).
- Later calls: predict 3.3–4.2 s, inbetween 4.4–5.2 s, describe 1.5–1.6 s, generate_batch n=2 2.7 s + 2.1 s.

**Local CPU** (GPU hidden, 2 cores):
- Model load: 37 s.
- generate (116 frames) 6.2 s, predict 4.9 s, inbetween 5.1 s.

**Observation:** the free CPU Space was not slower than my laptop GPU for single requests. One reason is the GPU
warm-up on the first call. The runs are single measurements of sampled motions with different lengths, so this is not
a controlled comparison.

**Older measurement** from the project notes (one run, before this session; the hardware was not recorded): 80 frames,
JSON response 111.5 KB on the wire, round trip 2.88 s, server compute 0.85 s.

## 4. Bandwidth (sizes computed for the 20 evaluation motions, not measured on the wire)

| What | Median | Range |
|---|---|---|
| Prompt text sent | 44 B | 32–87 B |
| JSON result returned (joints as text plus tokens) | 127.5 KB | 55–256 KB |
| Same joints as raw float32 | 24.8 KB | 10.6–51.7 KB |
| Same motion as tokens (16-bit ids) | 47 B | 20–98 B |

- The tokens are **528x smaller** than float32 joints, for every motion: 1 token covers 4 frames x 22 joints x
  3 floats.
- The JSON text is about **5.1x larger** than raw float32.
- **Honest caveat:** the current server decodes tokens into joints and sends the joints as JSON. The 47 B token form is
  only what a client could receive if it ran the VQ-VAE decoder itself. I did not build that client. The tokens are
  already in every response, and the client sends them back for describe, predict and inbetween; that part works and
  costs tens of bytes.

## 5. Continue it (predict) and Fill in the middle (inbetween): main finding
**Finding:** on motions that MotionGPT generated itself, both tasks usually return the input unchanged.

**Measurements on the Space:**
- **12 varied prompts:**
  - Continue gave a different ending for 1 of 12 ("stands still and then starts walking forward": 47 cm and 76 cm
    average joint difference).
  - The other 11 came back identical, or differed by less than 1 cm.
  - Fill in the middle returned the identical input for **12 of 12**.
- **Prompts that start with standing still (Continue, 3 tries each):**

  | Prompt | Changed | Average joint difference |
  |---|---|---|
  | stands still and then jumps | 3/3 | 9, 9, 27 cm |
  | stands still and then starts walking forward | 2/3 | 49, 28 cm |
  | stands still for a moment and then runs forward | 1/3 | 32 cm |
  | stands still and then waves | 2/3, too small to see | 1–2 cm |
  | stands still and then sits down | 0/3 | – |

- **Why it happens (checked locally on the model):**
  - The next-token probabilities were about 1.0 at almost every step (first steps: 1.0, 0.997, 1.0, 1.0, …).
  - Sampling does work: at temperature 3 and 10 the output becomes random, including ordinary text words.
  - At temperature 1.0, 1.3 and 1.6 with no top-k limit, 4 of 4 samples were identical to the original.
  - So the model recognises its own motion and completes it the same way.
  - Continue keeps only the first fifth of the motion. If that part is standing still, many continuations are
    plausible, and that is when it changes.
- **Context:** the paper evaluates these tasks on real motion-capture clips the model has not seen. I did not have
  that data, because the HumanML3D motions need AMASS.
- **What I changed in the client:**
  - Joints are orange during frames the model generated.
  - A notice appears when the result is identical to the input.
  - A Take 1 button lets you compare with the original.

**Related:** text-to-motion generation is often near-deterministic too.
- "a person waves with his right hand" gave identical tokens in both evaluation runs.
- "a person walks forward and then turns around" gave the same tokens with different seeds, on the Space and locally.
- Other prompts did vary (for example "a person jumps": 48–152 frames across runs).

## 6. Problems I ran into and what I did

| # | Problem | How it showed | What I did |
|---|---|---|---|
| 1 | Newer `transformers` ties the output layer to the input embeddings, but the checkpoint stores two different tensors | Garbage output (4-frame noise), no error | `app.py` unties them and loads both; a DIAG line in the log confirms it. Found before this session |
| 2 | Upstream code needs the full HumanML3D dataset just to read a feature count; generate() was missing the attention mask | Could not run inference without the dataset | Patches applied at startup (feature count fixed to 263, mask passed) |
| 3 | inbetween returned the model's raw tokens, but its joints were the original ends plus the generated middle | Describe / Continue on an in-between result worked on a different motion than the one shown | Return tokens spliced the same way as the joints (commit 417e2a9); verified by a test |
| 4 | ZeroGPU gives visitors who are not logged in a small GPU allowance, and the GitHub Pages client always counts as not logged in | "You have exceeded your ZeroGPU runs limit. Authenticate with a Hugging Face token for more quota" | Switched the Space to free CPU basic: no allowance, and fast enough (median 1.5 s compute). Did not put a token in the public page |
| 5 | Continue / Fill in the middle mostly reproduce the input | "Nothing changes" when clicking the buttons | Diagnosed as model confidence, not a bug (section 5); client now shows it clearly |
| 6 | The Space's own page has no Continue / Fill buttons | Confusion about where the features are | By design: the Space is the server, and the full UI is the separate client on GitHub Pages (the client-server split of Milestone 3) |
| 7 | Uploaded the GitHub copy of app.py to the Space, which lacked the unpushed fix | Found by comparing the Space's file with local commits | Re-uploaded the local file; verified byte-for-byte |
| 8 | GitHub Pages serves what is on GitHub, but local commits were not pushed (WSL git had no GitHub login) | The live page did not show client changes | Pushed with Windows git; the live page updated within about 35 s |
| 9 | Switching hardware restarts the Space and downloads the model again | Space unavailable during the switch | Took about 5 min from switch to ready |

## 7. Limitations and what was NOT done
- **No training or fine-tuning:** I used the pretrained checkpoint only.
- **No standard metrics:** no FID, R-precision, diversity or MultiModality scores. These need the HumanML3D motion
  data, which I never built (it needs AMASS).
- **Small evaluation:** 10 prompts x 2 runs, judged by automatic measurements and keyframes, not by human viewers and
  not blind. "Roundhouse" shape and exact wave motion were not checked.
- **Continue and Fill in the middle** were tested only on self-generated motions, where they mostly copy the input
  (section 5). They were not tested on real motion capture.
- **No real bandwidth comparison against video:** section 4 sizes are computed, and the server does not send tokens
  only.
- **Video or GIF upload as input:** dropped. The paper has no video input; motion-to-text takes motion tokens.
- **Free CPU Space limits:** it sleeps when idle, so the first request after a break waits for a restart (not timed
  for a plain wake-up). Requests run one at a time on 2 vCPUs.
- **Single measurements:** most timings in section 3 are single runs of sampled motions with different lengths.
