import os
import torch
import random
import json
from tqdm import tqdm
from pathlib import Path
from torchvision.transforms import v2
from aqqua_pytorch_lmdb_dataloader import make_aqqua_dataloader, AqQuaDatasetMap, AqQuaDatasetIterable

# --- Configuration ---
TRANSFORM = v2.Compose([
    v2.ToTensor(),
#    v2.RGB()
])

# The parent directory to start the recursive search
ROOT_DIR = Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data/IFCB")

LOADER_BATCH_SIZE = 512
NUM_WORKERS = 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Helper: TOML Parser ---
def get_image_set_name(toml_path):
    """
    Extracts 'image-set-name' from a TOML file without external dependencies.
    Assumes the format: image-set-name = "value"
    """
    try:
        with open(toml_path, "r") as f:
            for line in f:
                line = line.strip()
                if line.startswith("image-set-name"):
                    # Split by '=' and strip quotes/whitespace
                    parts = line.split("=")
                    if len(parts) == 2:
                        raw_value = parts[1].strip()
                        # Remove double quotes if present
                        return raw_value.strip('"')
    except Exception as e:
        print(f"Warning: Could not parse {toml_path}: {e}")
    
    # Fallback: use folder name if parsing fails
    return toml_path.parent.name

def compute_dataset_stats_welford_full(
    dataloader,
    device="cpu",
    log_every_batches=1,
):
    """
    Full-pass Welford computation of dataset mean/std.
    Logs running mean/std to tqdm.
    """

    mean = None
    M2 = None
    n = 0  # total number of pixels

    pbar = tqdm(enumerate(dataloader), desc="Welford Full Pass")

    for i, batch in pbar:
        #print(f"Processing batch {i+1} with {len(batch)} images")
        for img in batch:
            if img.dim() == 2:
                img = img.unsqueeze(0)  # (C,H,W)

            #print(f"  Image shape: {img.shape}, dtype: {img.dtype}")
            img = img.to(device, dtype=torch.float64)
            c, h, w = img.shape
            x = img.view(c, -1)  # (C, N_pixels)
            n_new = x.shape[1]

            batch_mean = x.mean(dim=1)
            batch_var = x.var(dim=1, unbiased=False)

            if mean is None:
                mean = batch_mean
                M2 = batch_var * n_new
                n = n_new
                continue

            delta = batch_mean - mean
            n_total = n + n_new

            mean += delta * (n_new / n_total)
            M2 += batch_var * n_new + delta.pow(2) * n * n_new / n_total
            n = n_total

        # ---- Logging ----
        if mean is not None and i % log_every_batches == 0:
            std = torch.sqrt(M2 / n)

            if mean.numel() == 1:
                pbar.set_postfix(
                    pixels=n,
                    mean=f"{mean.item():.6f}",
                    std=f"{std.item():.6f}",
                )
            else:
                pbar.set_postfix(
                    pixels=n,
                    mean=[f"{m:.4f}" for m in mean.tolist()],
                    std=[f"{s:.4f}" for s in std.tolist()],
                )

    variance = M2 / n
    std = torch.sqrt(variance)

    return mean.float().cpu(), std.float().cpu()

def variable_size_collate(batch):
    """
    Fixes the incorrect (H, C, W) shape to (C, H, W) and returns a list.
    """
    corrected_batch = []
    for img in batch:
        # If the shape is (H, C, W), move dimension 1 to position 0
        # Result: (1, H, W)
        if img.ndim == 3 and img.shape[1] == 1:
            img = img.permute(1, 0, 2)
        
        corrected_batch.append(img)
        
    return corrected_batch


# --- Main Logic ---

if __name__ == "__main__":
    if not ROOT_DIR.exists():
        raise FileNotFoundError(f"Root path not found: {ROOT_DIR}")

    print(f"Scanning recursively starting from: {ROOT_DIR}")
    
    # 1. Find all imageset.toml files recursively
    # Folders to ignore (names or full paths)
    BLACKLIST = {"aymp","aoos_Sikuliaq2025","aoos_Norseman0725","ecoa","hly2401","nwfsc_pacific_hake_survey"}

    toml_files = [
        p for p in ROOT_DIR.rglob("image-set.toml")
        if not any(part in BLACKLIST for part in p.parts)
    ]
    
    if not toml_files:
        print("No 'imageset.toml' files found.")
        exit()

    print(f"Found {len(toml_files)} datasets definition files.")
    
    final_json_data = {}

    for toml_path in toml_files:
        dataset_dir = toml_path.parent
        
        # 2. Extract Name from TOML
        dataset_name = get_image_set_name(toml_path)
        
        print(f"\n--- Processing: {dataset_name} ---")
        print(f"    Location: {dataset_dir}")

        # 3. Find LMDBs relative to this TOML file
        lmdb_files = list(dataset_dir.rglob("*.lmdb"))
        
        if not lmdb_files:
            print(f"    [Skip] No .lmdb files found in {dataset_dir}")
            continue
            
        print(f"    Found {len(lmdb_files)} .lmdb files.")

        # 4. Initialize Data
        dataset_map = AqQuaDatasetMap(
            lmdb_files=lmdb_files,
            transform=TRANSFORM,
        )

        dataloader_map = make_aqqua_dataloader(
            dataset=dataset_map,
            batch_size=LOADER_BATCH_SIZE,
            num_workers=NUM_WORKERS,
            sampler_type="sequential", 
            collate_fn=variable_size_collate,
        )

        # 5. Compute Stats
        try:
            mean, std = compute_dataset_stats_welford_full(
                dataloader=dataloader_map,
                device=DEVICE,
            )
            
            # Format results
            mean_list = [float(f"{x:.6f}") for x in mean.tolist()]
            std_list = [float(f"{x:.6f}") for x in std.tolist()]
            
            final_json_data[dataset_name] = [mean_list, std_list]
            
            print(f"    > Mean: {mean_list}")
            print(f"    > Std:  {std_list}")

        except Exception as e:
            print(f"    [Error] Failed to process {dataset_name}: {e}")

print("\n" + "="*20 + " FINAL JSON " + "="*20)

# Custom formatting: one entry per line
formatted_lines = ["{"]
for i, (key, value) in enumerate(final_json_data.items()):
    comma = "," if i < len(final_json_data) - 1 else ""
    formatted_lines.append(f'  "{key}": {json.dumps(value)}{comma}')
formatted_lines.append("}")

formatted_json = "\n".join(formatted_lines)
print(formatted_json)
print("="*52)

with open("final_stats.json", "w") as f:
    f.write(formatted_json)