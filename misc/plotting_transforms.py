import matplotlib.pyplot as plt
import torch
import numpy as np
import os
import torch
import random
import json
from tqdm import tqdm
from pathlib import Path
from torchvision.transforms import v2
import torchvision
from aqqua_pytorch_lmdb_dataloader import make_aqqua_dataloader, AqQuaDatasetMap, AqQuaDatasetIterable



TRANSFORM = v2.Compose([
    v2.ToTensor(),
    v2.RGB(),
])
TRANSFORM2 = v2.Compose([
    v2.ToTensor(),
    #v2.Grayscale(num_output_channels=3),
    v2.GaussianBlur(kernel_size=9, sigma=0.1),
    v2.RandomSolarize(threshold=0.5, p=1.0),
])

TRANSFORM2 = v2.Compose([
    v2.ToTensor(),
    v2.Grayscale(num_output_channels=3),
])
TRANSFORM3 = v2.Compose([
    v2.ToTensor(),
    v2.Grayscale(num_output_channels=3),
    v2.RandomApply(
        [v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)],
        p=1.0,
    ),
    #v2.RandomGrayscale(p=0.2),
])


TRANSFORM_NO_TO_TENSOR = lambda x: x

TRANSFORM_NO_TO_TENSOR2 = v2.Compose([
    v2.GaussianBlur(kernel_size=9, sigma=0.1),
    v2.RandomSolarize(threshold=0.5, p=0.2),
])
TRANSFORM_NO_TO_TENSOR3 = v2.Compose([
    v2.ToPILImage(),
    v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1),
])


ROOT_DIR = Path("/home/nick/Documents/data/eco/")

def variable_size_collate(batch):
    return batch

if __name__ == "__main__":

    # set seed for reproducibility
    random.seed(42)
    torch.manual_seed(42)
    lmdb_files = sorted(ROOT_DIR.rglob("*.lmdb"))
    dataset_map = AqQuaDatasetMap(
        lmdb_files=lmdb_files,
        transform=TRANSFORM,
    )

    dataloader_map = make_aqqua_dataloader(
        dataset=dataset_map,
        batch_size=64,
        num_workers=8,
        sampler_type="sequential", 
        collate_fn=variable_size_collate,
    )

    batch = next(iter(dataloader_map))

    n_rows = 10
    n_cols = 3
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 20))
    titles = ["Original", "Blur, Solarize", "Color Jitter, Grayscale"]

    def to_img(t):
        return np.clip(t.permute(1, 2, 0).cpu().numpy(), 0, 1)


    for i in range(n_rows):
        sample_image = batch[i+2]

        img_v1 = TRANSFORM(sample_image)
        img_v2 = TRANSFORM2(sample_image)
        img_v3 = TRANSFORM3(sample_image)
        
        row_images = [img_v1, img_v2, img_v3]

        for j in range(n_cols):
            ax = axes[i, j]
            ax.imshow(to_img(row_images[j]))
            
            if i == 0:
                ax.set_title(titles[j], fontweight='bold')
            
            ax.axis("off")

    plt.tight_layout()
    plt.show()