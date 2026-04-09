import math
import random
import warnings
from typing import Sequence, Tuple, Optional
from pathlib import Path
import os

import numpy as np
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
# Utility functions
# ---------------------------------------------------------------------------

def load_png_as_tensor(png_path: str) -> torch.Tensor:
    """
    Load a PNG image and convert to tensor [C, H, W] with float values in [0, 1].
    """
    from PIL import Image as PILImage
    img = PILImage.open(png_path).convert("RGB")
    img_array = np.array(img).astype("float32") / 255.0
    # [H, W, C] -> [C, H, W]
    img_tensor = torch.from_numpy(img_array).permute(2, 0, 1)
    return img_tensor


# ---------------------------------------------------------------------------
# Per-image comparison
# ---------------------------------------------------------------------------

def visualize_pair(img_tensor1: torch.Tensor, img_tensor2: torch.Tensor, idx: int, output_dir: Path, output_size: int = 224):
    """
    Compare two images side by side.
    img_tensor1, img_tensor2: [1, H, W] or [3, H, W] float tensors from two different folders.
    idx: global image index used for seeding and filename.

    Saves both a PNG and a PDF with the two images side by side.
    """
    seed = idx
    set_seed(seed)

    def to_np(t):
        # [C, H, W] -> [H, W, C], squeeze single channel -> [H, W]
        t = t.float().cpu()
        if t.shape[0] == 1:
            return t.squeeze(0).numpy()
        return t.permute(1, 2, 0).numpy()

    img1_np = to_np(img_tensor1)
    img2_np = to_np(img_tensor2)


    cmap = "gray" if img1_np.ndim == 2 else None

    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    titles = ["Folder 1", "Folder 2"]

    for ax, im, title in zip(axes, [img1_np, img2_np], titles):
        ax.imshow(im.clip(0, 1), cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    plt.tight_layout()

    fname = output_dir / f"image_pair_{idx:04d}_seed{seed}"
    plt.savefig(f"{fname}.png", bbox_inches="tight", dpi=120)
    plt.savefig(f"{fname}.pdf", bbox_inches="tight")  # vector PDF
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # ---- Configuration -----------------------------------------------------
    # Set these to your two LMDB folder paths OR set COMPARE_PNG_PATH to compare LMDB to a PNG
    LMDB_FOLDER_1 = "/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data/EcoTaxa/15933/ecotaxa-zooscan-15933-images-2253096893808640.lmdb"
    LMDB_FOLDER_2 = "/fast/project/HFMI_AqQua/masterthesis_nick/EcoTaxa"  # Change to second folder
    
    # If you want to compare LMDB images to a PNG file instead, set this path:
    # COMPARE_PNG_PATH = "/path/to/your/image.png"
    COMPARE_PNG_PATH = "/fast/project/HFMI_AqQua/masterthesis_nick/labeld/labeld/ZooScanNet/splits/train/Acartiidae/87385263.png"
    
    OUTPUT_DIR  = Path("/home/nick.lechtenboerger/Beyond-DinoV2/results/image_pairs")
    N_PAIRS     = 100  # Number of image pairs to visualize
    OUTPUT_SIZE = 224

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Determine comparison mode ------------------------------------------
    if COMPARE_PNG_PATH is not None:
        # Mode 1: Compare LMDB to PNG
        print(f"Comparing LMDB images to PNG: {COMPARE_PNG_PATH}")
        
        # Load the PNG once
        png_tensor = load_png_as_tensor(COMPARE_PNG_PATH)
        
        # Build dataloader for LMDB folder 1 only
        lmdb_files_1 = [p for p in Path(LMDB_FOLDER_1).rglob("*.lmdb")]
        print(f"Found {len(lmdb_files_1)} LMDB files in folder 1: {LMDB_FOLDER_1}")

        iterable1 = AqQuaDatasetIterable3(
            lmdb_files=lmdb_files_1,
            transform=v2.Compose([
                v2.ToTensor()
                ]),
            read_multiple=32,
        )

        dataloader_1 = make_aqqua_dataloader(
            dataset=iterable1,
            batch_size=1,
            num_workers=8,
        )

        collected = 0

        for batch1 in tqdm.tqdm(dataloader_1, desc="Image Pairs"):
            # Each batch is a list/tuple of samples
            for sample1 in batch1:
                if collected >= N_PAIRS:
                    break
                
                # Handle batch dimension if present
                if sample1.ndim == 4:
                    img_tensor1 = sample1.squeeze(0)
                else:
                    img_tensor1 = sample1

                visualize_pair(img_tensor1, png_tensor, idx=collected, output_dir=OUTPUT_DIR, output_size=OUTPUT_SIZE)
                collected += 1

            if collected >= N_PAIRS:
                break

        print(f"\nDone. Saved {collected} image pair comparisons to '{OUTPUT_DIR}/'")

    else:
        # Mode 2: Compare two LMDB folders
        print("Comparing two LMDB folders")
        
        # ---- build dataloaders -------------------------------------------------
        lmdb_files_1 = [p for p in Path(LMDB_FOLDER_1).rglob("*.lmdb")]
        lmdb_files_2 = [p for p in Path(LMDB_FOLDER_2).rglob("*.lmdb")]
        
        print(f"Found {len(lmdb_files_1)} LMDB files in folder 1: {LMDB_FOLDER_1}")
        print(f"Found {len(lmdb_files_2)} LMDB files in folder 2: {LMDB_FOLDER_2}")

        iterable1 = AqQuaDatasetIterable3(
            lmdb_files=lmdb_files_1,
            transform=v2.Compose([
                v2.ToTensor()
                ]),
            read_multiple=32,
        )

        iterable2 = AqQuaDatasetIterable3(
            lmdb_files=lmdb_files_2,
            transform=v2.Compose([
                v2.ToTensor()
                ]),
            read_multiple=32,
        )

        dataloader_1 = make_aqqua_dataloader(
            dataset=iterable1,
            batch_size=1,
            num_workers=8,
        )

        dataloader_2 = make_aqqua_dataloader(
            dataset=iterable2,
            batch_size=1,
            num_workers=8,
        )
        # -----------------------------------------------------------------------

        collected = 0

        for batch1, batch2 in tqdm.tqdm(zip(dataloader_1, dataloader_2), desc="Image Pairs"):
            # Each batch is a list/tuple of samples
            for sample1, sample2 in zip(batch1, batch2):
                if collected >= N_PAIRS:
                    break
                
                # Handle batch dimension if present
                if sample1.ndim == 4:
                    img_tensor1 = sample1.squeeze(0)
                else:
                    img_tensor1 = sample1
                
                if sample2.ndim == 4:
                    img_tensor2 = sample2.squeeze(0)
                else:
                    img_tensor2 = sample2

                visualize_pair(img_tensor1, img_tensor2, idx=collected, output_dir=OUTPUT_DIR, output_size=OUTPUT_SIZE)
                collected += 1

            if collected >= N_PAIRS:
                break

        print(f"\nDone. Saved {collected} image pair comparisons to '{OUTPUT_DIR}/'")

