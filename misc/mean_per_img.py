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
TRANSFORM2 = v2.Compose([
    v2.ToTensor(),
    v2.GaussianBlur(kernel_size=9, sigma=0.1),
    v2.RandomSolarize(threshold=0.5, p=0.2),
])
TRANSFORM3 = v2.Compose([
    v2.ToTensor(),
    v2.RandomApply(
        [v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)],
        p=0.8,
    ),
    v2.RandomGrayscale(p=0.2),
])

# For normalized case (no ToTensor needed)
# Use None for no transform, or use v2.Identity() if needed
TRANSFORM_NO_TO_TENSOR = lambda x: x

TRANSFORM_NO_TO_TENSOR2 = v2.Compose([
    v2.GaussianBlur(kernel_size=9, sigma=0.1),
    v2.RandomSolarize(threshold=0.5, p=0.2),
])
TRANSFORM_NO_TO_TENSOR3 = v2.Compose([
    v2.ToPILImage(),
    v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1),
    v2.RandomGrayscale(p=0.2),
])

ROOT_DIR = Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data/EcoTaxa")

BATCH_SIZE = 256
NUM_WORKERS = 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUT_DIR = Path("lmdb_histograms/ecotaxa")
OUT_DIR.mkdir(exist_ok=True, parents=True)

# ---------------- Utils ----------------
def variable_size_collate(batch):
    return [item.clone() for item in batch]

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
    Single plot helper for individual runs (legacy support).
    """
    values = values.numpy()
    num_channels = values.shape[1]

    plt.figure(figsize=(8, 5))
    
    if num_channels == 1:
        channel_labels = ["Grayscale"]
    elif num_channels == 3:
        channel_labels = ["Red", "Green", "Blue"]
    else:
        channel_labels = [f"Channel {c}" for c in range(num_channels)]
    
    for c in range(num_channels):
        plt.hist(
            values[:, c],
            bins=bins,
            alpha=0.5 if num_channels > 1 else 0.7,
            label=channel_labels[c],
            density=True,
        )

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Density")
    if num_channels > 1:
        plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def plot_comparison_grid(unnorm_dict, norm_dict, title, xlabel, out_path, bins=100):
    """
    Create a grid comparison:
    Row 0: Unnormalized
    Row 1: Normalized
    Cols: Channels (R, G, B)
    """
    # Grab shape info from the first available item
    reference_tensor = next(iter(unnorm_dict.values()))
    num_channels = reference_tensor.shape[1]
    
    if num_channels == 1:
        channel_labels = ["Grayscale"]
    elif num_channels == 3:
        channel_labels = ["Red", "Green", "Blue"]
    else:
        channel_labels = [f"Channel {c}" for c in range(num_channels)]
    
    # 2 Rows (Unnorm, Norm), N Columns (Channels)
    # squeeze=False ensures axes is always 2D array [row, col]
    fig, axes = plt.subplots(2, num_channels, figsize=(6 * num_channels, 10), squeeze=False)
    
    colors = ['blue', 'orange', 'green', 'red', 'purple']
    
    # Data grouping to iterate easily: (Row Index, Row Title, Data Dictionary)
    rows_config = [
        (0, "Unnormalized", unnorm_dict),
        (1, "Normalized", norm_dict)
    ]
    
    for row_idx, row_title, data_dict in rows_config:
        for c in range(num_channels):
            ax = axes[row_idx, c]
            
            for idx, (transform_name, values) in enumerate(data_dict.items()):
                values_np = values.numpy()
                ax.hist(
                    values_np[:, c],
                    bins=bins,
                    alpha=0.4,
                    label=transform_name,
                    density=True,
                    color=colors[idx % len(colors)],
                )
            
            # Formatting
            if row_idx == 0:
                ax.set_title(f"{channel_labels[c]} ({row_title})")
            else:
                ax.set_title(f"{channel_labels[c]} ({row_title})")
                
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Density")
            ax.legend(loc='upper right', fontsize='small')
            ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()

# ---------------- Main ----------------
if __name__ == "__main__":

    lmdb_files = sorted(ROOT_DIR.rglob("*.lmdb"))

    if not lmdb_files:
        raise RuntimeError("No LMDB files found.")

    print(f"Found {len(lmdb_files)} LMDB files")

    summary = {}
    
    # Define transforms for unnormalized case (returns numpy arrays, needs ToTensor)
    transforms_unnorm = {
        "original": TRANSFORM,
        "blur_solarize": TRANSFORM2,
        "color_jitter": TRANSFORM3,
    }
    
    # Define transforms for normalized case (returns tensors, no ToTensor needed)
    transforms_norm = {
        "original": TRANSFORM_NO_TO_TENSOR,
        "blur_solarize": TRANSFORM_NO_TO_TENSOR2,
        "color_jitter": TRANSFORM_NO_TO_TENSOR3,
    }
    
    # We will iterate: [False, True]
    normalization_states = [False, True]

    for lmdb_path in lmdb_files[:10]:
        print(f"\n=== Processing LMDB: {lmdb_path.name} ===")
        
        lmdb_name = lmdb_path.stem
        summary[lmdb_name] = {}
        
        # Containers to separate data for the final comparison plot
        # Structure: { 'transform_name': tensor }
        results_unnorm_means = {}
        results_unnorm_stds = {}
        results_norm_means = {}
        results_norm_stds = {}
        
        for norm_state in normalization_states:
            norm_str = "norm" if norm_state else "unnorm"
            print(f"  --- Normalize = {norm_state} ---")
            
            # Select the appropriate transform set based on normalization state
            transforms = transforms_norm if norm_state else transforms_unnorm
            
            for transform_name, transform in transforms.items():
                print(f"    Processing {transform_name}...")
                
                # --- NEW PARAMETER ADDED HERE ---
                dataset = AqQuaDatasetMap(
                    lmdb_files=[lmdb_path],
                    transform=transform,
                    normalize=norm_state
                )

                dataloader = make_aqqua_dataloader(
                    dataset=dataset,
                    batch_size=BATCH_SIZE,
                    num_workers=NUM_WORKERS,
                    sampler_type="sequential",
                    collate_fn=variable_size_collate,
                )

                means, stds = compute_per_image_stats(dataloader, DEVICE)
                
                # Store data in appropriate dict based on normalization state
                if norm_state:
                    results_norm_means[transform_name] = means
                    results_norm_stds[transform_name] = stds
                else:
                    results_unnorm_means[transform_name] = means
                    results_unnorm_stds[transform_name] = stds

                # Optional: Still save individual simple histograms
                full_name = f"{transform_name}_{norm_str}"
                plot_histograms(
                    means,
                    title=f"{lmdb_name} – Mean ({full_name})",
                    xlabel="Pixel mean",
                    out_path=OUT_DIR / f"{lmdb_name}_{full_name}_mean_hist.png",
                )
                
                # Store summary
                summary[lmdb_name][full_name] = {
                    "mean_mean": means.mean(dim=0).tolist(),
                    "mean_std": means.std(dim=0).tolist(),
                    "std_mean": stds.mean(dim=0).tolist(),
                    "std_std": stds.std(dim=0).tolist(),
                }

        # Create the grid comparison plots (2 Rows: Unnorm vs Norm)
        print(f"\n  Creating comparison plots for {lmdb_name}...")
        
        plot_comparison_grid(
            unnorm_dict=results_unnorm_means,
            norm_dict=results_norm_means,
            title=f"{lmdb_name} – Mean Comparison (Top: Unnorm, Bottom: Norm)",
            xlabel="Pixel Mean",
            out_path=OUT_DIR / f"{lmdb_name}_mean_comparison.png",
        )
        
        plot_comparison_grid(
            unnorm_dict=results_unnorm_stds,
            norm_dict=results_norm_stds,
            title=f"{lmdb_name} – Std Comparison (Top: Unnorm, Bottom: Norm)",
            xlabel="Pixel Std",
            out_path=OUT_DIR / f"{lmdb_name}_std_comparison.png",
        )

    with open(OUT_DIR / "lmdb_per_image_stats_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nDone. Histograms written to:", OUT_DIR)