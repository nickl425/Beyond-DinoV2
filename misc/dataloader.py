import os
from torchvision.transforms import v2
from aqqua_pytorch_lmdb_dataloader import make_aqqua_dataloader, AqQuaDatasetIterable, AqQuaDatasetMap
from pathlib import Path

transform = v2.Compose([
        v2.ToTensor(),
#        v2.RandomResizedCrop(224, scale=(0.08, 1.0)),
])

#lmdb_files = list(Path("/home/nick/Documents/data/MedPlanktonSet").rglob("*.lmdb"))
#lmdb_files = list(Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data/CPICS").rglob("*.lmdb"))
lmdb_files = list(Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data_imagesize/100/MedPlanktonSet").rglob("*.lmdb"))

testing = True

# normalization_stats = {
# 'phytodive_data': ([0.16, 0.1596, 0.1536], [0.2141, 0.2048, 0.1842]),
# 'huwo_data': ([0.1439, 0.1213, 0.0955], [0.1304, 0.1049, 0.0738]),
# 'huwo_data_12mp': ([0.126928, 0.142129, 0.149772], [0.152881, 0.161894, 0.166550]),
# 'mvco': ([0.722636], [0.154484]),
# 'MedPlanktonSet': ([0.655190], [0.086897]),
# 'cend10-24-meggs-summer-northsea': ([0.805750, 0.809000, 0.805325],[0.281697, 0.270231, 0.265940]),
# 'cend17-24-peltic-autumn-celticsea': ([0.649709, 0.644232, 0.638603],[0.403604, 0.399700, 0.394237]),
# 'cend06-25-herring-south-northsea-spring': ([0.612377, 0.608399, 0.606649],[0.213455, 0.203371, 0.200689]),
# }



dataset_iterable = AqQuaDatasetIterable(
                lmdb_files=lmdb_files,
                transform=transform,
                #return_metadata=True,
                normalize=True,
                #normalization_stats=normalization_stats,
            )

def variable_size_collate(batch):
    collated = []
    for img in batch:
        collated.append(img)
    return collated


dataloader_iterable = make_aqqua_dataloader(
    dataset=dataset_iterable,
    batch_size=2048,
    num_workers=32,
    collate_fn=variable_size_collate,
)


import torch
from tqdm import tqdm
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def compute_mean_std(dataloader, device=device): 
    channel_sum = None
    channel_sum_sq = None
    num_pixels = 0

    for i, images in tqdm(enumerate(dataloader), desc="Computing mean/std"):
        batch_on_device = [img.to(device, non_blocking=True).float() for img in images]

        if channel_sum is None:
            c = batch_on_device[0].shape[0]
            channel_sum = torch.zeros(c, device=device)
            channel_sum_sq = torch.zeros(c, device=device)

        flattened_batch = torch.cat([img.view(img.shape[0], -1) for img in batch_on_device], dim=1)
        
        channel_sum += flattened_batch.sum(dim=1)
        channel_sum_sq += (flattened_batch ** 2).sum(dim=1)
        num_pixels += flattened_batch.shape[1]
        if i > 100:
            break

    mean = channel_sum / num_pixels
    
    # Var = E[X^2] - (E[X])^2
    # Std = sqrt(Var)
    variance = (channel_sum_sq / num_pixels) - (mean ** 2)
    std = variance.sqrt()

    return mean.cpu(), std.cpu()


mean, std = compute_mean_std(dataloader_iterable, device=device)
print(f"Computed Mean: {mean}")
print(f"Computed Std: {std}")
print("lmdb files used:")
for file in lmdb_files:
    print(file)
