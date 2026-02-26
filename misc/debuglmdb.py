import os
from torchvision.transforms import v2
from aqqua_pytorch_lmdb_dataloader_dev import AqQuaDatasetIterable3, AqQuaDatasetIterable2, AqQuaDatasetIterable, make_aqqua_dataloader, AqQuaDatasetMapDebug
from aqqua_transforms import create_torchvision_compose
from pathlib import Path
import tqdm

transform = v2.Compose([
        v2.ToTensor(),
        v2.Grayscale(num_output_channels=1),
        v2.RandomResizedCrop(224, scale=(0.08, 1.0)),
        
])


lmdb_files = list(Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data/EcoTaxa").rglob("*.lmdb"))


testing = True


datase_map = AqQuaDatasetMapDebug(
                lmdb_files=lmdb_files,
                transform=transform,
                normalize=True,
                max_samples_per_lmdb=64,
            )

dataloader_map = make_aqqua_dataloader(
    dataset=datase_map,
    sampler_type="sequential",
    batch_size=64,
    num_workers=0,
)


for i, batch in enumerate(tqdm.tqdm(dataloader_map)):
    #print(f"Batch {i}: {len(batch)} items")
    pass