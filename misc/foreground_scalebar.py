import math
import random
import warnings
from typing import Sequence, Tuple, Optional
from pathlib import Path
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchvision.transforms import RandomResizedCrop, InterpolationMode
import torchvision.transforms as T
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import tqdm

# ---------------------------------------------------------------------------
# Paste your project imports here
# ---------------------------------------------------------------------------
import os
from torchvision.transforms import v2
from aqqua_pytorch_lmdb_dataloader_dev import AqQuaDatasetIterable3, AqQuaDatasetIterable2, AqQuaDatasetIterable, make_aqqua_dataloader, AqQuaDatasetMapDebug
from aqqua_transforms import create_torchvision_compose
from pathlib import Path
import tqdm
# ---------------------------------------------------------------------------


def get_dimensions(img: torch.Tensor) -> Tuple[int, int, int]:
    if img.ndim == 2:
        return 1, img.shape[0], img.shape[1]
    return img.shape[-3], img.shape[-2], img.shape[-1]


def resized_crop(img, i, j, h, w, size, interpolation, antialias):
    return TF.resized_crop(img, i, j, h, w, size, interpolation=interpolation, antialias=antialias)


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

        g_x = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=img.dtype, device=img.device)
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

        valid = ((ys > hb) & (ys < H - hb) & (xs > wb) & (xs < W - wb)).nonzero(as_tuple=False).squeeze(1)
        rand_idx = valid[random.randrange(len(valid))].item() if len(valid) else random.randrange(len(ys))
        cy, cx = ys[rand_idx].item(), xs[rand_idx].item()

        i = max(0, min(cy - h_c // 2, H - h_c))
        j = max(0, min(cx - w_c // 2, W - w_c))
        return i, j, h_c, w_c

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        mask = self._get_mask(img)
        params = self.get_params_foreground(img, self.scale, self.ratio, mask.nonzero(as_tuple=True))
        if params is None:
            return RandomResizedCrop(self.size, self.scale, self.ratio, self.interpolation, self.antialias)(img)
        i, j, h, w = params
        return resized_crop(img, i, j, h, w, list(self.size), self.interpolation, self.antialias)


# ---------------------------------------------------------------------------
# Seed
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Per-image comparison
# ---------------------------------------------------------------------------

def visualize_single(img_tensor: torch.Tensor, idx: int, output_dir: Path, output_size: int = 224):
    """
    img_tensor: [1, H, W] or [3, H, W] float tensor (already transformed by dataloader).
    idx: global image index used for seeding and filename.

    Saves both a PNG and a PDF. The original image is padded with letterboxing so
    that all three panel images share the same display height, keeping titles aligned.
    """
    seed = idx  # deterministic per image
    set_seed(seed)

    std_transform = RandomResizedCrop(size=output_size, scale=(0.1, 0.50))
    fg_transform  = RandomResizedCropForeground(size=output_size, scale=(0.1, 0.20))

    # Both transforms operate on the same input image
    std_crop = std_transform(img_tensor)
    fg_crop  = fg_transform(img_tensor)

    def to_np(t):
        # [C, H, W] -> [H, W, C], squeeze single channel -> [H, W]
        t = t.float().cpu()
        if t.shape[0] == 1:
            return t.squeeze(0).numpy()
        return t.permute(1, 2, 0).numpy()

    orig_np = to_np(img_tensor)
    std_np  = to_np(std_crop)
    fg_np   = to_np(fg_crop)

    # ------------------------------------------------------------------
    # Pad the original image to match the crop square size so that all
    # three axes have the same display height and titles stay aligned.
    # ------------------------------------------------------------------
    import numpy as np

    def pad_to_square(arr, target_size):
        """Letterbox-pad arr (H x W or H x W x C) to target_size x target_size."""
        h, w = arr.shape[:2]
        scale = min(target_size / h, target_size / w)
        new_h, new_w = int(round(h * scale)), int(round(w * scale))

        # Resize via PIL to avoid a torch/cv2 dependency here
        from PIL import Image as PILImage
        if arr.ndim == 2:
            pil = PILImage.fromarray((arr.clip(0, 1) * 255).astype("uint8"), mode="L")
            pil = pil.resize((new_w, new_h), PILImage.BILINEAR)
            resized = np.array(pil).astype("float32") / 255.0
        else:
            pil = PILImage.fromarray((arr.clip(0, 1) * 255).astype("uint8"))
            pil = pil.resize((new_w, new_h), PILImage.BILINEAR)
            resized = np.array(pil).astype("float32") / 255.0

        # Centre-pad with zeros (black)
        pad_top  = (target_size - new_h) // 2
        pad_left = (target_size - new_w) // 2
        if arr.ndim == 2:
            canvas = np.ones((target_size, target_size), dtype="float32")
            canvas[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized
        else:
            canvas = np.ones((target_size, target_size, arr.shape[2]), dtype="float32")
            canvas[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized

        return canvas

    orig_display = pad_to_square(orig_np, output_size)

    cmap = "gray" if orig_np.ndim == 2 else None

    fig, axes = plt.subplots(1, 3, figsize=(6, 2.2))
    titles = ["Original", "Baseline", "Foreground-aware"]

    for ax, im, title in zip(axes, [orig_display, std_np, fg_np], titles):
        ax.imshow(im.clip(0, 1), cmap=cmap)
        ax.set_title(title, fontsize=8)
        ax.axis("off")

    axes[2].title.set_color("#b5121b")
    plt.tight_layout()

    fname = output_dir / f"crop_comparison_{idx:04d}_seed{seed}"
    plt.savefig(f"{fname}.png", bbox_inches="tight", dpi=120)
    plt.savefig(f"{fname}.pdf", bbox_inches="tight")  # vector PDF
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    OUTPUT_DIR  = Path("/home/nick.lechtenboerger/Beyond-DinoV2/results/foreground")
    N_IMAGES    = 100
    OUTPUT_SIZE = 224

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- build dataloader --------------------------------------------------
    lmdb_files = [
        p for p in Path("/fast/project/HFMI_AqQua/masterthesis_nick/EcoTaxa").rglob("*.lmdb")
    ]

    iterable3 = AqQuaDatasetIterable3(
        lmdb_files=lmdb_files,
        transform=v2.Compose([
            v2.ToTensor()
            ]),
        read_multiple=32,
    )

    dataloader_iterable3 = make_aqqua_dataloader(
        dataset=iterable3,
        batch_size=1,
        num_workers=8,
    )
    # -----------------------------------------------------------------------

    collected = 0

    for batch in tqdm.tqdm(dataloader_iterable3, desc="Batches"):
        # batch is a list/tuple of dicts; each dict has an 'image' key
        for sample in batch:
            print(sample.shape)
            if collected >= N_IMAGES:
                break
            if sample.ndim == 4:
                img_tensor = sample.squeeze(0)
            else:
                img_tensor = sample          # [1, H, W] or [3, H, W]

            visualize_single(img_tensor, idx=collected, output_dir=OUTPUT_DIR, output_size=OUTPUT_SIZE)
            collected += 1

        if collected >= N_IMAGES:
            break

    print(f"\nDone. Saved {collected} comparison images to '{OUTPUT_DIR}/'")