import json
import sys
from pathlib import Path

import h5py
import numpy


def load_embeddings(fl, split: str = "train"):
    """Load embeddings from HDF5 file."""
    print(f"Loading embeddings from {fl} for split '{split}'...")
    with h5py.File(str(fl), "r") as f:
        
        if split not in f:
            raise KeyError(f"Split '{split}' not found in cache")

        grp = f[split]
        embeddings = grp["embeddings"][:]
        labels = [
            x.decode("utf-8") if isinstance(x, bytes) else x for x in grp["labels"][:]
        ]
        sample_ids = [
            x.decode("utf-8") if isinstance(x, bytes) else x
            for x in grp["sample_ids"][:]
        ]

    return embeddings, labels, sample_ids


def main():
    fl = Path("/fast/project/HFMI_AqQua/masterthesis_nick/embedding_cache/dinov3_dinov3_vit7b16_pretrain_lvd1689m-a955f4ea_splits_embeddings.h5")
    #out_fl = fl.with_suffix(".jsonl")

    embeddings, labels, sample_ids = load_embeddings(str(fl))

    print(embeddings[:2], labels[:2], sample_ids[:2])


if __name__ == "__main__":
    main()