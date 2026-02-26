import os
from torchvision.transforms import v2
from aqqua_pytorch_lmdb_dataloader_dev import AqQuaDatasetIterable3, AqQuaDatasetIterable2, AqQuaDatasetIterable, make_aqqua_dataloader, AqQuaDatasetMap
from aqqua_transforms import create_torchvision_compose
from pathlib import Path

transform = v2.Compose([
        v2.ToTensor(),
        v2.Grayscale(num_output_channels=1),
        v2.RandomResizedCrop(224, scale=(0.08, 1.0)),
        
])


lmdb_files = list(Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data/").rglob("*.lmdb"))

testing = True


datase_map = AqQuaDatasetMap(
                lmdb_files=lmdb_files,
                transform=transform,
                normalize=True,
            )


dataset_iterable3 = AqQuaDatasetIterable3(
                lmdb_files=lmdb_files,
                transform=transform,
                normalize=True,
                buffer_size=4096,
            )

dataset_iterable2 = AqQuaDatasetIterable2(
                lmdb_files=lmdb_files,
                transform=transform,
                normalize=True,
                num_reading_heads=16,
            )


dataset_iterable = AqQuaDatasetIterable(
                lmdb_files=lmdb_files,
                transform=transform,
                normalize=True,
            )



dataloader = make_aqqua_dataloader(
    dataset=dataset_iterable,
    batch_size=64,
    num_workers=16,
)

dataloader2 = make_aqqua_dataloader(
    dataset=dataset_iterable2,
    batch_size=64,
    num_workers=16,
)

dataloader3 = make_aqqua_dataloader(
    dataset=dataset_iterable3,
    batch_size=64,
    num_workers=8,
)

dataloader_map = make_aqqua_dataloader(
    dataset=datase_map,
    sampler_type="sequential",
    batch_size=64,
    num_workers=16,
)

import time
import torch
from tqdm import tqdm

def benchmark_dataloader(dataloader, name, limit=1000000):
    print(f"\n--- Benchmarking: {name} ---")
    
    # Warm-up (initializes workers and pulls first batch)
    it = iter(dataloader)
    _ = next(it)
    
    start_time = time.perf_counter()
    total_images = 0
    
    try:
        # Using tqdm for visual progress and ETA
        for i, batch in enumerate(tqdm(dataloader, desc=name)):
            # If batch is a list (from your custom collate) or a tensor
            batch_size = len(batch) if isinstance(batch, list) else batch.shape[0]
            total_images += batch_size
            
            if total_images >= limit:
                break
                
    except Exception as e:
        print(f"Error during {name}: {e}")
    
    end_time = time.perf_counter()
    duration = end_time - start_time
    imgs_per_sec = total_images / duration
    
    print(f"\nResults for {name}:")
    print(f"Total Images: {total_images:,}")
    print(f"Total Time:   {duration:.2f}s")
    print(f"Throughput:   {imgs_per_sec:.2f} images/sec")
    
    return imgs_per_sec

# Execute Benchmarks
# Note: Ensure your GPU isn't the bottleneck by not moving to .cuda() 
# unless you specifically want to test the transfer speed too.
#speed_map = benchmark_dataloader(dataloader_map, "MapDataset V1")
speed3 = benchmark_dataloader(dataloader3, "IterableDataset V3", limit=1000000)
#speed1 = benchmark_dataloader(dataloader, "IterableDataset V1")
# speed2 = benchmark_dataloader(dataloader2, "IterableDataset V2")


# # Comparison
# improvement = (speed2 / speed1 - 1) * 100
# print(f"\nV2 is {improvement:.2f}% {'faster' if improvement > 0 else 'slower'} than V1.")