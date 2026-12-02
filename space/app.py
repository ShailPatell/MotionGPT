"""MotionGPT as a service: text prompt in, 22-joint motion out.

Runs as a Hugging Face Space (Gradio SDK, ZeroGPU) and also in Colab for testing.
First start bootstraps the authors' code: clone, patch for current libraries, download weights.
API (gradio_client): generate(prompt, seed) -> dict; generate_batch(prompt, n) -> list; describe(tokens) -> caption; predict(tokens) / inbetween(tokens) -> dict; render_preview(result) -> gif path
"""
import json, os, shutil, subprocess, sys, time

import gradio as gr
import numpy as np
import torch

try:
    import spaces
    GPU = spaces.GPU(duration=60)
except ImportError:                       # Colab / local: no ZeroGPU
    def GPU(fn):
        return fn

UPSTREAM = "https://github.com/OpenMotionLab/MotionGPT"
UPSTREAM_COMMIT = "001aaca8d0ee218fc17f8265d11ac124044fe42f"   # the commit the patches below were written against
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REPO = os.path.join(HERE, "MotionGPT")
FPS = 20


def sh(cmd, **kw):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, **kw)


def bootstrap():
    """Clone the authors' repo, patch it, and fetch weights. Safe to run more than once."""
    if not os.path.exists(os.path.join(REPO, "demo.py")):
        os.makedirs(REPO, exist_ok=True)
        sh(f"cd {REPO} && git init -q && git fetch -q --depth 1 {UPSTREAM} {UPSTREAM_COMMIT} && git checkout -q FETCH_HEAD")

    # Patch 1: skip loading the full HumanML3D dataset (only used to read the feature count, 263)
    p = os.path.join(REPO, "mGPT/data/HumanML3D.py")
    s = open(p).read()
    old = '''        self._sample_set = self.get_sample_set(overrides={"split": "test", "tiny": True})
        self.nfeats = self._sample_set.nfeats
        cfg.DATASET.NFEATS = self.nfeats'''
    new = '''        # Demo patch: HumanML3D motion features are always 263-dimensional.
        self.nfeats = 263
        cfg.DATASET.NFEATS = self.nfeats'''
    if old in s:
        open(p, "w").write(s.replace(old, new))

    # Patch 2: pass the attention mask to generate()
    p = os.path.join(REPO, "mGPT/archs/mgpt_lm.py")
    s = open(p).read()
    old = "                source_input_ids,\n                max_length=max_length,"
    new = "                source_input_ids,\n                attention_mask=source_attention_mask,\n                max_length=max_length,"
    if old in s:
        open(p, "w").write(s.replace(old, new, 1))

    # Evaluator statistics (mean/std) and word vectors
    os.chdir(REPO)
    if not os.path.exists("deps/t2m/t2m/VQVAEV3_CB1024_CMT_H1024_NRES3/meta/mean.npy"):
        sh("bash prepare/download_t2m_evaluators.sh")
        nested, target = "deps/t2m/t2m/t2m", "deps/t2m/t2m"
        if os.path.exists(nested):
            for name in os.listdir(nested):
                src, dst = os.path.join(nested, name), os.path.join(target, name)
                if os.path.isdir(src):
                    shutil.copytree(src, dst, dirs_exist_ok=True)
                else:
                    shutil.copy(src, dst)
        if os.path.exists("deps/t2m/glove") and not os.path.exists("deps/glove/our_vab_data.npy"):
            shutil.copytree("deps/t2m/glove", "deps/glove", dirs_exist_ok=True)

    # spaCy English model (the repo's text metrics load it while the model is being built)
    import spacy
    try:
        spacy.load("en_core_web_sm")
    except OSError:
        sh(f"{sys.executable} -m spacy download en_core_web_sm")

    # Weights from Hugging Face (not git-lfs: a missing git-lfs silently saves tiny stub files)
    from huggingface_hub import snapshot_download
    if not os.path.exists("deps/flan-t5-base/model.safetensors"):
        snapshot_download("google/flan-t5-base", local_dir="deps/flan-t5-base",
                          allow_patterns=["*.json", "spiece.model", "model.safetensors"])
    if not os.path.exists("checkpoints/MotionGPT-base/motiongpt_s3_h3d.tar"):
        snapshot_download("OpenMotionLab/MotionGPT-base", local_dir="checkpoints/MotionGPT-base")


def load_model():
    bootstrap()
    os.chdir(REPO)
    sys.path.insert(0, REPO)
    sys.argv = ["app", "--cfg", "./configs/config_h3d_stage3.yaml", "--task", "t2m"]
    from mGPT.config import parse_args
    from mGPT.data.build_data import build_data
    from mGPT.models.build_model import build_model

    cfg = parse_args(phase="demo")
    cfg.FOLDER = cfg.TEST.FOLDER
    datamodule = build_data(cfg)
    model = build_model(cfg, datamodule)
    state_dict = torch.load(cfg.TEST.CHECKPOINTS, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict(state_dict)

    # Silent-bug fix: newer transformers ties lm_head to the input embeddings, but this checkpoint
    # stores two different tensors. Untie them and load both, otherwise the output is garbage (no error).
    lm = model.lm.language_model
    tied = lm.lm_head.weight.data_ptr() == lm.shared.weight.data_ptr()
    print("DIAG lm_head tied to shared:", tied, flush=True)
    ck_shared = state_dict.get("lm.language_model.shared.weight")
    ck_head = state_dict.get("lm.language_model.lm_head.weight")
    if ck_shared is not None and ck_head is not None:
        if tied:
            lm.config.tie_word_embeddings = False
            lm.lm_head.weight = torch.nn.Parameter(lm.lm_head.weight.detach().clone())
        with torch.no_grad():
            lm.shared.weight.copy_(ck_shared)
            lm.lm_head.weight.copy_(ck_head)
    model.eval()
    model.to("cuda" if torch.cuda.is_available() else "cpu")   # ZeroGPU wants .to("cuda") at module level
    return model


t0 = time.time()
MODEL = load_model()
print(f"model ready in {time.time() - t0:.1f} s", flush=True)


def _decode(tokens):
    """Motion tokens -> joints (frames, 22, 3), same decode path as MotionGPT.forward()."""
    feats = MODEL.vae.decode(tokens)
    return MODEL.feats2joints(feats)[0].detach().cpu().numpy().astype(np.float32)


def _clean_prompt(prompt):
    prompt = (prompt or "").strip()
    if not prompt:
        raise gr.Error("Please type a prompt.")
    if not prompt.lower().startswith("generate"):       # the model was instruction-tuned on "Generate ..."
        prompt = "Generate " + prompt[0].lower() + prompt[1:]
    return prompt


def _one(prompt):
    t = time.time()
    with torch.no_grad():
        outs, _ = MODEL.lm.generate_direct([prompt], do_sample=True)
        tokens = outs[0]
        if tokens.numel() < 2:
            raise gr.Error("The model produced no motion for this prompt. Try rewording it.")
        joints = _decode(tokens)
    return {
        "prompt": prompt,
        "fps": FPS,
        "frames": int(joints.shape[0]),
        "seconds_on_server": round(time.time() - t, 2),
        "tokens": [int(x) for x in tokens.cpu().tolist()],   # the whole motion as ~50 integers
        "joints": np.round(joints, 3).tolist(),
    }


@GPU
def generate(prompt: str, seed: int = -1) -> dict:
    """Text -> motion. Returns prompt, fps, frames, tokens, and joints [frames][22][3] (Y-up, metres)."""
    prompt = _clean_prompt(prompt)
    if seed is not None and seed >= 0:
        torch.manual_seed(int(seed))
    return _one(prompt)


@GPU
def generate_batch(prompt: str, n: int = 3) -> list:
    """Several different samples of the same prompt (the output is sampled, so each one differs)."""
    prompt = _clean_prompt(prompt)
    n = max(1, min(int(n), 4))
    return [_one(prompt) for _ in range(n)]


@GPU
def describe(tokens: list) -> str:
    """Motion -> text. Takes the motion tokens returned by generate() and returns a caption."""
    try:
        ids = [int(x) for x in tokens]
    except Exception:
        raise gr.Error("tokens must be a list of integers.")
    if not (2 <= len(ids) <= 200) or min(ids) < 0 or max(ids) > 511:
        raise gr.Error("tokens must be 2 to 200 integers between 0 and 511.")
    t = torch.tensor(ids, dtype=torch.long, device=MODEL.device)
    with torch.no_grad():
        caps = MODEL.lm.generate_conditional(motion_tokens=[t], lengths=[len(ids)], task="m2t", stage="test")
    return caps[0]


def _check_tokens(tokens):
    try:
        ids = [int(x) for x in tokens]
    except Exception:
        raise gr.Error("tokens must be a list of integers.")
    if not (8 <= len(ids) <= 200) or min(ids) < 0 or max(ids) > 511:
        raise gr.Error("tokens must be 8 to 200 integers between 0 and 511 (use the tokens from generate).")
    return torch.tensor(ids, dtype=torch.long, device=MODEL.device)


def _pack(task, prompt, joints, tokens, given, t0):
    return {
        "task": task, "prompt": prompt, "fps": FPS, "frames": int(joints.shape[0]),
        "seconds_on_server": round(time.time() - t0, 2),
        "given": given,                                       # frame ranges [start, end) that came from the input motion
        "tokens": [int(x) for x in tokens.cpu().tolist()],
        "joints": np.round(joints, 3).tolist(),
    }


@GPU
def predict(tokens: list) -> dict:
    """Motion prediction: keep the first fifth of the motion and let the model continue it."""
    t0 = time.time()
    t = _check_tokens(tokens)
    n = int(t.numel())
    ms = MODEL.lm.motion_token_to_string([t], [n])[0].split(">")
    split = n // 5 + 1
    prompt = "Predict motion: " + ">".join(ms[:split]) + f"><motion_id_{MODEL.lm.m_codebook_size + 1}>"
    with torch.no_grad():
        outs, _ = MODEL.lm.generate_direct([prompt], max_length=128, do_sample=True)
        head = t[: n // 5]
        cont = torch.clamp(outs[0], 0, 511)
        if cont.numel() < 1:
            raise gr.Error("The model returned no continuation. Try again.")
        full = torch.cat((head, cont))
        joints = _decode(full)
    return _pack("predict", "Predict motion", joints, full, [[0, int(head.numel()) * 4]], t0)


@GPU
def inbetween(tokens: list) -> dict:
    """Motion in-between: keep the first and last quarter and let the model fill in the middle."""
    t0 = time.time()
    t = _check_tokens(tokens)
    n = int(t.numel())
    ms = MODEL.lm.motion_token_to_string([t], [n])[0].split(">")
    split2, split3 = n // 4 + 1, n // 4 * 3 + 1
    masked = ">".join(ms[:split2]) + ">" + f"<motion_id_{MODEL.lm.m_codebook_size + 2}>" * (split3 - split2) + ">".join(ms[split3:])
    prompt = "Complete the masked motion: " + masked
    with torch.no_grad():
        feats0 = MODEL.vae.decode(t)                          # the given motion as features, (1, T, 263)
        T = int(feats0.shape[1])
        outs, _ = MODEL.lm.generate_direct([prompt], max_length=128, do_sample=True)
        gen = torch.clamp(outs[0], 0, 511)
        if gen.numel() < 2:
            raise gr.Error("The model returned no motion for the gap. Try again.")
        mid = MODEL.vae.decode(gen)[:, T // 4: T // 4 * 3]
        feats = torch.cat((feats0[:, : T // 4], mid, feats0[:, T // 4 * 3:]), dim=1)
        joints = MODEL.feats2joints(feats)[0].detach().cpu().numpy().astype(np.float32)
    tail_start = T // 4 + int(mid.shape[1])
    # Return tokens spliced the same way as the joints (1 token = 4 frames), so Describe / Continue / Fill
    # on this result work on the motion that is shown, not on the model's raw sequence with its own ends.
    q, q3 = n // 4, n // 4 * 3
    spliced = torch.cat((t[:q], gen[q:q3], t[q3:]))
    return _pack("inbetween", "Complete the masked motion", joints, spliced, [[0, T // 4], [tail_start, int(joints.shape[0])]], t0)


def render_preview(result: dict) -> str:
    """Server-side preview GIF (CPU). API clients can skip this and draw the joints themselves."""
    from render_motion import render
    joints = np.array(result["joints"], dtype=np.float32)
    out = os.path.join("/tmp", f"preview_{int(time.time() * 1000)}")
    render(joints, result["prompt"], out, size=420, gif_step=3, write_mp4=False)
    return out + ".gif"


with gr.Blocks(title="MotionGPT as a service") as demo:
    gr.Markdown("# MotionGPT: text to motion\nType what the person should do. The server returns 22 3D joints per frame (20 fps).")
    box = gr.Textbox(label="Prompt", value="a person walks forward and then turns around")
    go = gr.Button("Generate", variant="primary")
    with gr.Row():
        gif = gr.Image(label="Preview", type="filepath")
        raw = gr.JSON(label="Result (joints truncated in view)")
    stash = gr.State()
    desc_btn = gr.Button("Describe this motion")
    caption = gr.Textbox(label="Caption written by the model", interactive=False)

    def ui_generate(p):
        r = generate(p)
        gif_path = render_preview(r)
        shown = {k: v for k, v in r.items() if k != "joints"}
        shown["joints_preview"] = r["joints"][:2]
        return gif_path, shown, r

    go.click(ui_generate, box, [gif, raw, stash], api_name=False)
    desc_btn.click(lambda r: describe(r["tokens"]) if r else "Generate a motion first.", stash, caption, api_name=False)
    # public API endpoints for the separate client
    gr.api(generate, api_name="generate")
    gr.api(generate_batch, api_name="generate_batch")
    gr.api(describe, api_name="describe")
    gr.api(predict, api_name="predict")
    gr.api(inbetween, api_name="inbetween")
    gr.api(render_preview, api_name="render_preview")

if __name__ == "__main__":
    demo.launch()
