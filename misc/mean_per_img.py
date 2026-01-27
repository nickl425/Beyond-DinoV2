import os
import torch
import json
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from pathlib import Path
from torchvision.transforms import v2

from aqqua_pytorch_lmdb_dataloader import (
    make_aqqua_dataloader,
    AqQuaDatasetMap,
)

# ---------------- Configuration ----------------
TRANSFORM = v2.Compose([
    v2.ToTensor(),
])

ROOT_DIR = Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data/CPICS/huwo_data")

BATCH_SIZE = 256
NUM_WORKERS = 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUT_DIR = Path("lmdb_histograms")
OUT_DIR.mkdir(exist_ok=True)

# ---------------- Utils ----------------
def variable_size_collate(batch):
    return batch

def compute_per_image_stats(dataloader, device):
    """
    Returns:
        means: Tensor [N, C]
        stds:  Tensor [N, C]
    """
    all_means = []
    all_stds = []

    for batch in tqdm(dataloader, desc="Computing per-image stats"):
        for img in batch:
            if img.dim() == 2:
                img = img.unsqueeze(0)  # (C,H,W)

            img = img.to(device, dtype=torch.float32)

            c, h, w = img.shape
            x = img.view(c, -1)

            mean = x.mean(dim=1)
            std = x.std(dim=1, unbiased=False)

            all_means.append(mean.cpu())
            all_stds.append(std.cpu())

    return torch.stack(all_means), torch.stack(all_stds)

def plot_histograms(values, title, xlabel, out_path, bins=100):
    """
    values: Tensor [N, C]
    """
    values = values.numpy()
    num_channels = values.shape[1]

    plt.figure(figsize=(8, 5))
    for c in range(num_channels):
        plt.hist(
            values[:, c],
            bins=bins,
            alpha=0.5,
            label=f"Channel {c}",
            density=True,
        )

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

# ---------------- Main ----------------
if __name__ == "__main__":

    lmdb_files = sorted(ROOT_DIR.rglob("*.lmdb"))

    if not lmdb_files:
        raise RuntimeError("No LMDB files found.")

    print(f"Found {len(lmdb_files)} LMDB files")

    summary = {}

    for lmdb_path in lmdb_files:
        print(f"\n=== Processing LMDB ===")
        print(lmdb_path)

        dataset = AqQuaDatasetMap(
            lmdb_files=[lmdb_path],
            transform=TRANSFORM,
        )

        dataloader = make_aqqua_dataloader(
            dataset=dataset,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            sampler_type="sequential",
            collate_fn=variable_size_collate,
        )

        means, stds = compute_per_image_stats(dataloader, DEVICE)

        # Save histograms
        lmdb_name = lmdb_path.stem

        plot_histograms(
            means,
            title=f"{lmdb_name} – per-image mean",
            xlabel="Pixel mean",
            out_path=OUT_DIR / f"{lmdb_name}_mean_hist.png",
        )

        plot_histograms(
            stds,
            title=f"{lmdb_name} – per-image std",
            xlabel="Pixel std",
            out_path=OUT_DIR / f"{lmdb_name}_std_hist.png",
        )

        # Store numeric summary (optional)
        summary[lmdb_name] = {
            "mean_mean": means.mean(dim=0).tolist(),
            "mean_std": means.std(dim=0).tolist(),
            "std_mean": stds.mean(dim=0).tolist(),
            "std_std": stds.std(dim=0).tolist(),
            "num_images": means.shape[0],
        }

    # Save JSON summary
    with open(OUT_DIR / "lmdb_per_image_stats_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nDone. Histograms written to:", OUT_DIR)
