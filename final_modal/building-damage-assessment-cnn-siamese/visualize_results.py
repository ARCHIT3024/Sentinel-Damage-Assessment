import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path

COLORS = {
    0: [0,   0,   0],
    1: [0,   255, 0],
    2: [255, 255, 0],
    3: [255, 128, 0],
    4: [255, 0,   0],
}

def colorize_mask(mask):
    colored = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls, color in COLORS.items():
        colored[mask == cls] = color
    return colored

def visualize(pre_path, post_path, pred_path, out_path):
    pre  = cv2.imread(pre_path)
    post = cv2.imread(post_path)
    pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)

    if pre is None:
        print(f"ERROR: Could not read pre image: {pre_path}")
        return
    if post is None:
        print(f"ERROR: Could not read post image: {post_path}")
        return
    if pred is None:
        print(f"ERROR: Could not read prediction: {pred_path}")
        return

    pre  = cv2.cvtColor(pre,  cv2.COLOR_BGR2RGB)
    post = cv2.cvtColor(post, cv2.COLOR_BGR2RGB)
    dmg  = colorize_mask(pred)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(pre);  axes[0].set_title("Pre-Disaster")
    axes[1].imshow(post); axes[1].set_title("Post-Disaster")
    axes[2].imshow(dmg);  axes[2].set_title("Damage Map")

    legend = [
        Patch(color=[c/255 for c in COLORS[1]], label="No Damage"),
        Patch(color=[c/255 for c in COLORS[2]], label="Minor Damage"),
        Patch(color=[c/255 for c in COLORS[3]], label="Major Damage"),
        Patch(color=[c/255 for c in COLORS[4]], label="Destroyed"),
    ]
    axes[2].legend(handles=legend, loc="lower right")
    for ax in axes: ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")

# --- Paths ---
PATCH_DIR = r"E:\Data Science Project\final_modal\xBD_sliced\raw\train\images"
PRED_DIR  = r"E:\Data Science Project\final_modal\xBD_sliced\raw\train\predictions"
VIZ_DIR   = r"E:\Data Science Project\final_modal\my_visualizations"
os.makedirs(VIZ_DIR, exist_ok=True)

pred_files = list(Path(PRED_DIR).glob("*.png"))
print(f"Found {len(pred_files)} prediction files")

for pred_path in pred_files[:6]:
    stem = pred_path.stem  # e.g. guatemala-volcano_00000000_0

    # Split off the patch number from the end
    # stem = "guatemala-volcano_00000000_0"
    # base = "guatemala-volcano_00000000", patch_num = "0"
    parts     = stem.rsplit('_', 1)
    base      = parts[0]
    patch_num = parts[1]

    pre_img  = os.path.join(PATCH_DIR, f"{base}_pre_disaster_{patch_num}.png")
    post_img = os.path.join(PATCH_DIR, f"{base}_post_disaster_{patch_num}.png")
    out_img  = os.path.join(VIZ_DIR,   f"{stem}_viz.png")

    if os.path.exists(pre_img) and os.path.exists(post_img):
        visualize(pre_img, post_img, str(pred_path), out_img)
    else:
        print(f"Skipping {stem}")
        print(f"  Expected pre:  {pre_img}")
        print(f"  Expected post: {post_img}")