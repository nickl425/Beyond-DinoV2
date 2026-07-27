import os
import torch
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from pathlib import Path
from torchvision.transforms import v2

from aqqua_pytorch_lmdb_dataloader import (
    make_aqqua_dataloader,
    AqQuaDatasetMap,
)

print("Torch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name())
print("Arch list:", torch.cuda.get_arch_list())
print("CUDA usable:", torch.cuda.is_available())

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


TRANSFORM_NO_TO_TENSOR = lambda x: x

TRANSFORM_NO_TO_TENSOR2 = v2.Compose([
    v2.GaussianBlur(kernel_size=9, sigma=0.1),
    v2.RandomSolarize(threshold=0.5, p=0.9),
])
TRANSFORM_NO_TO_TENSOR3 = v2.Compose([
    v2.ToPILImage(),
    v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1),
    v2.RandomGrayscale(p=0.9),
])

ROOT_DIR = Path("/home/nick/Downloads/phytodive_data")

BATCH_SIZE = 256
NUM_WORKERS = 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUT_DIR = Path("lmdb_histograms/ecotaxa")
OUT_DIR.mkdir(exist_ok=True, parents=True)



# ---------------- Utils ----------------


import torchvision.utils as vutils


def plot_pairwise_comparison(orig_unnorm, aug_unnorm, orig_norm, aug_norm, aug_name, stat_type, out_path):
    """
    Creates a 2x2 plot:
    [Original Unnorm vs Aug Unnorm] | [Original Norm vs Aug Norm]
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # helper to plot to a specific axis
    def plot_sub(ax, data_orig, data_aug, title):
        # Taking mean across channels for simplicity in the 2x2 view, 
        # or you can plot just the first channel
        ax.hist(data_orig[:, 0].numpy(), bins=100, alpha=0.5, label="Original", density=True, color='blue')
        ax.hist(data_aug[:, 0].numpy(), bins=100, alpha=0.5, label=aug_name, density=True, color='orange')
        ax.set_title(title)
        ax.legend()

    plot_sub(axes[0, 0], orig_unnorm, aug_unnorm, f"Unnormalized: Original vs {aug_name}")
    plot_sub(axes[0, 1], orig_norm, aug_norm, f"Normalized: Original vs {aug_name}")
    
    # If you want to see the effect on STDs as well, you could use the second row 
    # for the same comparison but for STDs, or leave it for the second transformation.
    # To follow your request of 4 plots (2 for ColorJitter, 2 for Solarize), 
    # we call this function twice.

    plt.suptitle(f"Transformation Impact: {aug_name} ({stat_type})", fontsize=16)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def visualize_batch_grid_padded(batch, title="Augmentation Preview", target_size=256):
    """
    Resizes images to fit within target_size while maintaining aspect ratio,
    padding the remaining space with black borders.
    """
    images = batch[:9]
    processed_images = []

    for img in images:
        # 1. Handle Grayscale -> RGB
        if img.shape[0] == 1:
            img = img.repeat(3, 1, 1)

        # 2. Calculate aspect ratio and new size
        # We want the max dimension to be target_size
        _, h, w = img.shape
        scale = target_size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        
        # 3. Resize with aspect ratio preserved
        img_resized = v2.functional.resize(img, [new_h, new_w], antialias=True)

        # 4. Pad to make it a perfect square (target_size x target_size)
        pad_h = target_size - new_h
        pad_w = target_size - new_w
        
        # Padding is (left, top, right, bottom)
        padding = [pad_w // 2, pad_h // 2, pad_w - (pad_w // 2), pad_h - (pad_h // 2)]
        img_padded = v2.functional.pad(img_resized, padding, fill=0) # fill=0 is black
        
        processed_images.append(img_padded)

    # Now all images are target_size x target_size
    grid = vutils.make_grid(processed_images, nrow=3, padding=5, normalize=True)
    
    plt.figure(figsize=(12, 12))
    plt.imshow(grid.permute(1, 2, 0).cpu().numpy())
    plt.title(title, fontsize=16)
    plt.axis("off")
    
    save_path = OUT_DIR / f"{title.lower().replace(' ', '_')}.png"
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1)
    plt.close()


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

    for lmdb_path in lmdb_files[:1]:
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

                first_batch = next(iter(dataloader))
                visualize_batch_grid_padded(first_batch, title=f"Padded_Preview_{transform_name}")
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