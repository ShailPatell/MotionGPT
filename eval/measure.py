"""Usage: python eval/measure.py raw.json measures.json. Automatic measurements on the 20 evaluation motions (SMPL 22-joint order, Y-up, metres, 20 fps)."""
import json, sys
import numpy as np

PELVIS, LHIP, RHIP, LKNEE, RKNEE, LANK, RANK, LFOOT, RFOOT, HEAD, LWRI, RWRI = 0, 1, 2, 4, 5, 7, 8, 10, 11, 15, 20, 21
FPS = 20


def measure(J):
    J = np.array(J, dtype=np.float64)
    J[..., 1] -= J[..., 1].min()                           # ground = lowest joint over the clip (as the client does)
    T = len(J)
    root = J[:, PELVIS, [0, 2]]
    step = np.linalg.norm(np.diff(root, axis=0), axis=1)
    speed = np.convolve(step * FPS, np.ones(5) / 5, mode="same") if T > 5 else step * FPS
    across = J[:, LHIP] - J[:, RHIP]                        # person's right -> left
    face = np.cross(across, [0, 1, 0])[:, [0, 2]]           # facing direction on the floor
    ang = np.unwrap(np.arctan2(face[:, 0], face[:, 1]))
    vel = root[-1] - root[0]
    fwd = float(np.dot(vel, face.mean(0)) / (np.linalg.norm(vel) * np.linalg.norm(face.mean(0)) + 1e-9))
    feet_min = J[:, [LANK, RANK, LFOOT, RFOOT], 1].min(1)
    m = {
        "frames": T, "seconds": T / FPS,
        "path_m": float(step.sum()), "net_m": float(np.linalg.norm(vel)),
        "fwd_cos": fwd,                                     # +1: moved the way it faces
        "turn_deg": float(np.degrees(ang[-1] - ang[0])),
        "abs_turn_deg": float(np.degrees(np.abs(np.diff(ang)).sum())),
        "peak_speed": float(speed.max()), "end_speed": float(speed[-10:].mean()),
        "both_feet_air_m": float(feet_min.max() - np.median(feet_min)),
        "air_frames": int((feet_min - np.median(feet_min) > 0.08).sum()),
        "Lwrist_over_head": float((J[:, LWRI, 1] - J[:, HEAD, 1]).max()),
        "Rwrist_over_head": float((J[:, RWRI, 1] - J[:, HEAD, 1]).max()),
        "Lwrist_rise": float(J[:, LWRI, 1].max() - J[0, LWRI, 1]),
        "Rwrist_rise": float(J[:, RWRI, 1].max() - J[0, RWRI, 1]),
        "Lfoot_max": float(J[:, LANK, 1].max()), "Rfoot_max": float(J[:, RANK, 1].max()),
        "knee_min": float(J[:, [LKNEE, RKNEE], 1].min()),
        "pelvis_start": float(J[:5, PELVIS, 1].mean()), "pelvis_min": float(J[:, PELVIS, 1].min()),
        "pelvis_end": float(J[-5:, PELVIS, 1].mean()),
    }
    # jumping jacks: count frames with both wrists above head AND ankles wider than hips by > 0.25 m
    ank_w = np.linalg.norm(J[:, LANK, [0, 2]] - J[:, RANK, [0, 2]], axis=1)
    open_ = (J[:, LWRI, 1] > J[:, HEAD, 1]) & (J[:, RWRI, 1] > J[:, HEAD, 1]) & (ank_w > 0.45)
    m["jj_open_episodes"] = int(((open_[1:].astype(int) - open_[:-1].astype(int)) == 1).sum() + open_[0])
    return m


if __name__ == "__main__":
    raw = json.load(open(sys.argv[1]))
    res = []
    for r in raw:
        m = measure(r["joints"]); m.update(id=r["id"], run=r["run"], prompt=r["prompt"],
                                           server_s=r["seconds_on_server"], rtt=r["rtt"], tokens=len(r["tokens"]))
        res.append(m)
    json.dump(res, open(sys.argv[2], "w"), indent=1)
    keys = ["path_m", "net_m", "fwd_cos", "turn_deg", "abs_turn_deg", "peak_speed", "end_speed", "both_feet_air_m",
            "Lwrist_over_head", "Rwrist_over_head", "Lfoot_max", "Rfoot_max", "knee_min", "pelvis_start", "pelvis_min",
            "pelvis_end", "jj_open_episodes"]
    for m in res:
        print(m["id"], m["run"], m["frames"], " ".join(f"{k}={m[k]:.2f}" if isinstance(m[k], float) else f"{k}={m[k]}" for k in keys))
