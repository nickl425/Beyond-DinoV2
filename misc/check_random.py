import torch
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import time

from aqqua_pytorch_lmdb_dataloader_dev import AqQuaDatasetIterable3, AqQuaDatasetIterable2, AqQuaDatasetIterable, make_aqqua_dataloader
from aqqua_transforms import create_torchvision_compose


def test_randomness_distribution():
    # 1. Setup paths
    image_folder = "/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data/"


    BLACKLIST = {"aymp","aoos_Sikuliaq2025","aoos_Norseman0725","ecoa","hly2401","nwfsc_pacific_hake_survey"}

    lmdb_files = [
        p for p in Path(image_folder).rglob("*.lmdb")
        if not any(part in BLACKLIST for part in p.parts)
    ]
    
    #lmdb_files = list(Path(image_folder).rglob("*.lmdb"))
    transform = create_torchvision_compose(use_foreground_crop=True, grayscale=False)

    print(f"Total LMDB files found: {len(lmdb_files)}")
 
    dataset = AqQuaDatasetIterable3(
        lmdb_files=lmdb_files,
        return_img_key=True,  
        return_metadata=False,
        transform=transform,
        normalize=True,
        # buffer_size=1024,
        # read_multiple=32,
        debug_mode=True,
    )

    print("Creating DataLoader...")
    start_time = time.time()
    loader = make_aqqua_dataloader(
        dataset=dataset, 
        batch_size=32, 
        num_workers=8, 
    )
    end_time = time.time()
    print(f"DataLoader creation took {end_time - start_time:.2f} seconds")

    print(f"Total LMDB files found: {len(lmdb_files)}")
    for i, (img, img_keys, lmdb_idx) in enumerate(loader):
        if i >= 50: break
        
        lmdb_list = lmdb_idx.cpu().numpy().tolist()
        print(f"Batch {i}:")
        print(f"  Unique LMDBs: {len(set(lmdb_list))}")
        print(f"  First 10 LMDB indices: {lmdb_list[:10]}")
        print(f"  First 10 img_keys: {img_keys.cpu().numpy().tolist()[:10]}")
        print()

if __name__ == "__main__":
    test_randomness_distribution()