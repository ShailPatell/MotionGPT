"""Render a MotionGPT / HumanML3D joint file (T x 22 x 3, Y-up, 20 fps) to MP4 and GIF.
Usage: python render_motion.py 00_out.npy "a person walks forward" out_name
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio

FPS = 20
# HumanML3D kinematic chains: right leg, left leg, spine+head, left arm, right arm
CHAINS = [[0, 2, 5, 8, 11], [0, 1, 4, 7, 10], [0, 3, 6, 9, 12, 15], [9, 14, 17, 19, 21], [9, 13, 16, 18, 20]]
COLORS = ["#d1495b", "#2e86ab", "#333333", "#2e86ab", "#d1495b"]  # right = red, left = blue


def load(path):
    j = np.load(path)
    if j.ndim == 4:  # (batch, T, 22, 3)
        j = j[0]
    return j.astype(np.float32)


def render(joints, title, out_base, size=640, view=(12, -60), half_extent=1.0, gif_step=2, write_mp4=True):
    j = joints.copy()
    j[..., 1] -= j[..., 1].min()                 # feet on the ground
    root = j[:, 0, [0, 2]].copy()                # root XZ path
    # smooth the camera path so it does not jitter
    k = 9
    pad = np.pad(root, ((k // 2, k // 2), (0, 0)), mode="edge")
    cam = np.stack([np.convolve(pad[:, i], np.ones(k) / k, mode="valid") for i in range(2)], 1)
    top = max(j[..., 1].max() + 0.1, 1.8)
    frames = []
    fig = plt.figure(figsize=(size / 100, size / 100), dpi=100)
    ax = fig.add_subplot(111, projection="3d")
    for t in range(len(j)):
        ax.cla()
        cx, cz = cam[t]
        ax.set_xlim(cx - half_extent, cx + half_extent)
        ax.set_ylim(cz - half_extent, cz + half_extent)
        ax.set_zlim(0, top)
        ax.set_box_aspect((1, 1, top / (2 * half_extent)))
        ax.view_init(elev=view[0], azim=view[1])
        ax.set_axis_off()
        # ground plane with a grid that stays fixed in the world, so walking is visible
        g0x, g0z = np.floor(cx - half_extent), np.floor(cz - half_extent)
        xs = np.arange(g0x, cx + half_extent + 1, 0.5)
        zs = np.arange(g0z, cz + half_extent + 1, 0.5)
        for x in xs:
            ax.plot([x, x], [zs[0], zs[-1]], [0, 0], color="#d0d0d0", lw=0.7)
        for z in zs:
            ax.plot([xs[0], xs[-1]], [z, z], [0, 0], color="#d0d0d0", lw=0.7)
        # shadow
        ax.scatter(j[t, :, 0], j[t, :, 2], 0, s=14, c="#00000022", depthshade=False)
        # body: plot (x, z, y) so that Y is up
        for chain, c in zip(CHAINS, COLORS):
            p = j[t, chain]
            ax.plot(p[:, 0], p[:, 2], p[:, 1], color=c, lw=4.5, solid_capstyle="round")
        ax.scatter(j[t, :, 0], j[t, :, 2], j[t, :, 1], s=22, c="white", edgecolors="#222222", linewidths=0.8, depthshade=False)
        fig.suptitle(f"{title}\nframe {t + 1}/{len(j)}", fontsize=10, y=0.97)
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    if write_mp4:
        imageio.mimsave(out_base + ".mp4", frames, fps=FPS, macro_block_size=1)
    imageio.mimsave(out_base + ".gif", frames[::gif_step], duration=gif_step / FPS, loop=0)  # same real-time speed
    return len(frames)


if __name__ == "__main__":
    path, title, out = sys.argv[1:4]
    print(render(load(path), title, out), "frames written")
