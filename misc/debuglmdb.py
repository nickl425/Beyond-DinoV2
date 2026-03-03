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


lmdb_files = [
        p for p in Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data_imagesize/50/").rglob("*.lmdb") 
        if "EcoTaxa" not in p.parts
    ]




testing = True


# dataset = AqQuaDatasetMapDebug(
#     lmdb_files=lmdb_files,
#     transform=transform,
#     read_multiple=128,
# )

# dataloader_map = make_aqqua_dataloader(
#     dataset=dataset,
#     sampler_type="sequential",
#     batch_size=64,
#     num_workers=0,
# )


iterable3 = AqQuaDatasetIterable3(
    lmdb_files=lmdb_files,
    transform=transform,
    read_multiple=128,
)

dataloader_iterable3 = make_aqqua_dataloader(
    dataset=iterable3,
    batch_size=64,
    num_workers=8,
)

for i, batch in enumerate(tqdm.tqdm(dataloader_iterable3)):
    # print(f"Batch {i}: {len(batch)} items")
    # print(batch[0].shape)
    if i >= 1000:
        break
    pass