"""
crop_heatmap_aggregate_white.py
─────────────────────────────────
Walks every image in all subfolders of a root directory, samples N crop
centers per image for both the standard RandomResizedCrop and the
foreground-aware variant, accumulates everything into two global density
maps, then renders a 3-panel figure:

  [ mean original image ]  [ aggregated std heatmap ]  [ aggregated fg heatmap ]

The "mean original" is the per-pixel average of all images after resizing
them to CANONICAL_SIZE — it gives a visual sense of what the dataset looks
like, and the heatmap overlays are spatially aligned to it.

White variant with publication-ready styling (ICLR/NeurIPS).

Usage
─────
  python crop_heatmap_aggregate_white.py            # uses ROOT_DIR below
  python crop_heatmap_aggregate_white.py /path/to/dataset
"""

import math
import random
import sys
from pathlib import Path
from typing import Sequence, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchvision.transforms import RandomResizedCrop, InterpolationMode
import torchvision.transforms as T
from PIL import Image, UnidentifiedImageError
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter


# ---------------------------------------------------------------------------
# Config — edit these
# ---------------------------------------------------------------------------
ROOT_DIR       = "/fast/project/HFMI_AqQua/masterthesis_nick/labeld/labeld/ZooScanNet"
TARGET_IMAGES  = 5_000_000  # iterate through dataset until this many images processed
CACHE_FILE     = "heatmap_cache.npz"  # persistent cache file
N_SAMPLES      = 1     # crop samples per image (total = N_SAMPLES × n_images × 2)
SCALE_STD      = (0.1, 0.50)
SCALE_FG       = (0.1, 0.20)
OUTPUT_SIZE    = 224     # size passed to the crop transforms
CANONICAL_SIZE = (256, 256)   # (H, W) — all heatmaps and avg-img accumulate here
SIGMA_FRAC     = 0.03
SEED           = 0
IMAGE_EXTS     = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}
OUT_DIR        = "."

# ---------------------------------------------------------------------------
# Publication-ready color scheme (white background)
# ---------------------------------------------------------------------------
STYLE = dict(
    fig_fc      = "white",
    ax_fc       = "white",
    title_color = "black",
    fg_color    = "black",
    cbar_color  = "black",
    cmap        = "viridis",
    alpha       = 0.65,
    dpi         = 300,
    font        = "serif",
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_dimensions(img: torch.Tensor) -> Tuple[int, int, int]:
    if img.ndim == 2:
        return 1, img.shape[0], img.shape[1]
    return img.shape[-3], img.shape[-2], img.shape[-1]


def resized_crop(img, i, j, h, w, size, interpolation, antialias):
    return TF.resized_crop(img, i, j, h, w, size,
                           interpolation=interpolation, antialias=antialias)


def find_images(root: Path) -> list:
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

def save_cache(cache_file: str, avg_acc: np.ndarray, hm_std: np.ndarray,
               hm_fg: np.ndarray, n_ok: int):
    """Save accumulated data to a persistent cache file."""
    np.savez(cache_file, avg_acc=avg_acc, hm_std=hm_std, hm_fg=hm_fg, n_ok=n_ok)
    print(f"  cached {cache_file} (n_ok={n_ok:,})")


def load_cache(cache_file: str) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int]]:
    """Load accumulated data from cache. Returns (avg_acc, hm_std, hm_fg, n_ok) or None."""
    if Path(cache_file).exists():
        data = np.load(cache_file)
        return data['avg_acc'], data['hm_std'], data['hm_fg'], int(data['n_ok'])
    return None


def finalize_heatmaps(avg_acc: np.ndarray, hm_std: np.ndarray, hm_fg: np.ndarray, n_ok: int):
    """Compute final normalized images from raw accumulators."""
    cH, cW = CANONICAL_SIZE
    avg_img = (avg_acc / n_ok).clip(0, 1).astype(np.float32)
    
    # smooth + normalise heatmaps
    sigma = SIGMA_FRAC * max(cH, cW)
    hm_std = gaussian_filter(hm_std.astype(np.float32), sigma=sigma)
    hm_fg  = gaussian_filter(hm_fg.astype(np.float32),  sigma=sigma)
    hm_std /= hm_std.max() + 1e-8
    hm_fg  /= hm_fg.max()  + 1e-8
    
    return avg_img, hm_std, hm_fg


# ---------------------------------------------------------------------------
# RandomResizedCropForeground (identical to crop_heatmap.py)
# ---------------------------------------------------------------------------

class RandomResizedCropForeground(nn.Module):
    def __init__(
        self,
        size: Sequence[int],
        scale: Tuple[float, float] = (0.08, 1.0),
        ratio: Tuple[float, float] = (3.0 / 4.0, 4.0 / 3.0),
        percentile: float = 50.0,
        interpolation: InterpolationMode = InterpolationMode.BILINEAR,
        antialias: Optional[bool] = False,
    ):
        super().__init__()
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        self.scale = scale
        self.ratio = ratio
        self.percentile = percentile
        self.interpolation = interpolation
        self.antialias = antialias

    def _sobel_mask(self, img: torch.Tensor) -> torch.Tensor:
        if img.ndim == 2:
            img = img.unsqueeze(0)
        if img.ndim == 3:
            img = img.unsqueeze(0)
        if not torch.is_floating_point(img):
            img = img.float()
        if img.shape[1] > 1:
            img = img.mean(dim=1, keepdim=True)

        g_x = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]],
                            dtype=img.dtype, device=img.device)
        g_y = g_x.t()
        kernels = torch.stack([g_x, g_y]).unsqueeze(1)
        grad = F.conv2d(img, kernels, padding=1)
        mag = torch.sqrt(torch.sum(grad ** 2, dim=1))

        numel = mag.numel()
        k = max(1, min(int((1 - self.percentile / 100.0) * numel), numel))
        try:
            thresh = mag.flatten().float().kthvalue(k).values
        except RuntimeError:
            thresh = torch.quantile(mag.float(), 1 - self.percentile / 100.0)

        return (mag > thresh).squeeze(0)

    def _get_mask(self, img: torch.Tensor) -> torch.Tensor:
        input_img = img if img.ndim >= 3 else img.unsqueeze(0)
        mask = self._sobel_mask(input_img).float().unsqueeze(0).unsqueeze(0)
        mask = F.max_pool2d(mask, kernel_size=3, stride=1, padding=1)
        mask = -F.max_pool2d(-mask, kernel_size=3, stride=1, padding=1)
        return mask.squeeze().bool()

    @staticmethod
    def get_params_foreground(img, scale, ratio, foreground_pixels):
        C, H, W = get_dimensions(img)
        ys, xs = foreground_pixels
        if len(ys) == 0:
            return None

        area = H * W
        target_area = area * random.uniform(scale[0], scale[1])
        log_ratio = torch.log(torch.tensor(ratio))
        ar = math.exp(random.uniform(log_ratio[0].item(), log_ratio[1].item()))

        h_c = int(round(math.sqrt(target_area / ar)))
        w_c = int(round(math.sqrt(target_area * ar)))
        hb, wb = h_c // 8, w_c // 8

        valid = (
            (ys > hb) & (ys < H - hb) & (xs > wb) & (xs < W - wb)
        ).nonzero(as_tuple=False).squeeze(1)
        rand_idx = (valid[random.randrange(len(valid))].item()
                    if len(valid) else random.randrange(len(ys)))
        cy, cx = ys[rand_idx].item(), xs[rand_idx].item()

        i = max(0, min(cy - h_c // 2, H - h_c))
        j = max(0, min(cx - w_c // 2, W - w_c))
        return i, j, h_c, w_c

    def get_center(self, img: torch.Tensor) -> Tuple[float, float]:
        mask = self._get_mask(img)
        params = self.get_params_foreground(
            img, self.scale, self.ratio, mask.nonzero(as_tuple=True))
        if params is None:
            i, j, h, w = RandomResizedCrop.get_params(img, self.scale, self.ratio)
        else:
            i, j, h, w = params
        return i + h / 2.0, j + w / 2.0


# ---------------------------------------------------------------------------
# Accumulation helpers
# ---------------------------------------------------------------------------

def _norm_center(cy, cx, H, W, cH, cW):
    """Map a center from (H,W) image space to canonical (cH,cW) grid coords."""
    return cy / H * cH, cx / W * cW


def accumulate_image(images: list,
                     n_samples: int,
                     scale_std, scale_fg,
                     output_size: int,
                     canonical_size: Tuple[int, int],
                     target_count: int = None,
                     avg_acc: np.ndarray = None,
                     hm_std: np.ndarray = None,
                     hm_fg: np.ndarray = None,
                     n_ok: int = 0):
    """
    Iterate over images (multiple times if needed) until target_count is reached.
    Accumulates raw values:
      - avg_acc  : sum of all resized images
      - hm_std   : raw density accumulator for standard crop centers
      - hm_fg    : raw density accumulator for fg crop centers
    Returns (avg_acc, hm_std, hm_fg, n_ok).
    """
    cH, cW = canonical_size
    resize_tf = T.Resize((cH, cW), antialias=True)
    fg_transform = RandomResizedCropForeground(size=output_size, scale=scale_fg)

    # Initialize or use provided accumulators
    if avg_acc is None:
        avg_acc = np.zeros((cH, cW, 3), dtype=np.float64)
    if hm_std is None:
        hm_std = np.zeros((cH, cW), dtype=np.float64)
    if hm_fg is None:
        hm_fg = np.zeros((cH, cW), dtype=np.float64)
    if target_count is None:
        target_count = len(images)  # process all once by default

    iteration = 0
    checkpoint_interval = 500  # save cache every N images processed

    while n_ok < target_count:
        iteration += 1
        print(f"\n  Iteration {iteration}: processing dataset …")
        start_n_ok = n_ok

        for idx, path in enumerate(images):
            if n_ok >= target_count:
                break

            try:
                img_pil = Image.open(path).convert("RGB")
                img = T.ToTensor()(img_pil)           # (3, H, W)
                _, H, W = get_dimensions(img)

                # accumulate resized image for average
                img_small = resize_tf(img)             # (3, cH, cW)
                avg_acc  += img_small.permute(1, 2, 0).numpy()

                # standard crop centers → map to canonical grid
                for _ in range(n_samples):
                    i, j, h, w = RandomResizedCrop.get_params(img, scale_std, (3/4, 4/3))
                    cy, cx = i + h / 2.0, j + w / 2.0
                    ncy, ncx = _norm_center(cy, cx, H, W, cH, cW)
                    iy, ix = int(np.clip(ncy, 0, cH - 1)), int(np.clip(ncx, 0, cW - 1))
                    hm_std[iy, ix] += 1

                # fg crop centers → map to canonical grid
                for _ in range(n_samples):
                    cy, cx = fg_transform.get_center(img)
                    ncy, ncx = _norm_center(cy, cx, H, W, cH, cW)
                    iy, ix = int(np.clip(ncy, 0, cH - 1)), int(np.clip(ncx, 0, cW - 1))
                    hm_fg[iy, ix] += 1

                n_ok += 1
                
                # periodic checkpoint saves
                if n_ok % checkpoint_interval == 0:
                    print(f"    {n_ok:,} images processed — saving checkpoint …")
                    save_cache(CACHE_FILE, avg_acc, hm_std, hm_fg, n_ok)
                elif (n_ok - start_n_ok) % 50 == 0 or (n_ok - start_n_ok) == 1:
                    print(f"    iteration progress: {n_ok - start_n_ok:,} / {len(images)}")
                    
            except (UnidentifiedImageError, OSError, ValueError, RuntimeError) as e:
                pass  # silently skip errors to keep processing fast
                continue

        images_in_iteration = n_ok - start_n_ok
        if images_in_iteration == 0:
            raise RuntimeError("No images could be loaded in this iteration.")

    if n_ok == 0:
        raise RuntimeError("No images could be loaded.")

    # Save final checkpoint
    save_cache(CACHE_FILE, avg_acc, hm_std, hm_fg, n_ok)
    
    # Return raw accumulators (not normalized)
    return avg_acc, hm_std, hm_fg, n_ok


# ---------------------------------------------------------------------------
# Figure renderer (publication-ready white version)
# ---------------------------------------------------------------------------

def _render_figure(img_np, hm_std, hm_fg, n_images, n_samples):
    s = STYLE
    total = n_images * n_samples
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), dpi=150)
    fig.patch.set_facecolor(s["fig_fc"])

    base_kw = dict(fontsize=11, pad=8, fontfamily=s["font"], fontweight="normal")

    axes[0].imshow(img_np)
    axes[0].set_title(f"Mean Image\n({n_images} images)",
                      color=s["title_color"], **base_kw)

    axes[1].imshow(img_np)
    im1 = axes[1].imshow(hm_std, cmap=s["cmap"], alpha=s["alpha"], vmin=0, vmax=1)
    axes[1].set_title(f"Baseline Crops\n(n = {total:,})",
                      color=s["title_color"], **base_kw)

    axes[2].imshow(img_np)
    im2 = axes[2].imshow(hm_fg, cmap=s["cmap"], alpha=s["alpha"], vmin=0, vmax=1)
    axes[2].set_title(f"Foreground-Aware\n(n = {total:,})",
                      color=s["fg_color"], **base_kw)

    for ax in axes:
        ax.axis("off")
        ax.set_facecolor(s["ax_fc"])
        for spine in ax.spines.values():
            spine.set_visible(False)

    cbar_ax = fig.add_axes([0.93, 0.12, 0.015, 0.75])
    cb = fig.colorbar(im2, cax=cbar_ax)
    cb.set_label("Density", color=s["cbar_color"],
                 fontsize=10, fontfamily=s["font"])
    cb.ax.yaxis.set_tick_params(color=s["cbar_color"], labelsize=8)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=s["cbar_color"], fontsize=8)
    cb.outline.set_edgecolor("#333333")
    cb.outline.set_linewidth(0.8)

    plt.subplots_adjust(left=0.02, right=0.91, top=0.92, bottom=0.05, wspace=0.08)
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(root_dir: str):
    random.seed(SEED)
    torch.manual_seed(SEED)

    root = Path(root_dir)
    print(f"Scanning {root} …")
    images = find_images(root)
    print(f"Found {len(images)} images in dataset.")

    if not images:
        print("No images found — check ROOT_DIR and IMAGE_EXTS.")
        return

    # Check for existing cache
    cache_data = load_cache(CACHE_FILE)
    if cache_data is not None:
        avg_acc, hm_std, hm_fg, n_ok = cache_data
        print(f"Loaded cache: {n_ok:,} images already processed.")
        
        if n_ok >= TARGET_IMAGES:
            print(f"Target of {TARGET_IMAGES:,} images already reached. Using cached data.")
            avg_img, hm_std_final, hm_fg_final = finalize_heatmaps(avg_acc, hm_std, hm_fg, n_ok)
        else:
            print(f"Continuing from {n_ok:,} to reach {TARGET_IMAGES:,} …")
            avg_acc, hm_std, hm_fg, n_ok = accumulate_image(
                images, N_SAMPLES, SCALE_STD, SCALE_FG,
                OUTPUT_SIZE, CANONICAL_SIZE,
                target_count=TARGET_IMAGES,
                avg_acc=avg_acc, hm_std=hm_std, hm_fg=hm_fg, n_ok=n_ok
            )
            print(f"Done. Accumulated {n_ok:,} images total.")
            avg_img, hm_std_final, hm_fg_final = finalize_heatmaps(avg_acc, hm_std, hm_fg, n_ok)
    else:
        print(f"No cache found. Accumulating {TARGET_IMAGES:,} images …")
        avg_acc, hm_std, hm_fg, n_ok = accumulate_image(
            images, N_SAMPLES, SCALE_STD, SCALE_FG,
            OUTPUT_SIZE, CANONICAL_SIZE,
            target_count=TARGET_IMAGES,
        )
        print(f"Done. Successfully processed {n_ok:,} images.")
        avg_img, hm_std_final, hm_fg_final = finalize_heatmaps(avg_acc, hm_std, hm_fg, n_ok)

    fig = _render_figure(avg_img, hm_std_final, hm_fg_final, n_ok, N_SAMPLES)

    Path("plots_white").mkdir(parents=True, exist_ok=True)
    prefix = Path("plots_white") / "heatmap_aggregate_white"
    fig.savefig(f"{prefix}.png", bbox_inches="tight",
                facecolor=fig.get_facecolor(), dpi=300)
    fig.savefig(f"{prefix}.pdf", bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {prefix}.png / .pdf")


if __name__ == "__main__":
    root = "/fast/project/HFMI_AqQua/masterthesis_nick/labeld/labeld/ZooScanNet"
    main(root)
