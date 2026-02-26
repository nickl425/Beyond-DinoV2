import logging
from pathlib import Path
from collections import defaultdict
from typing import List, Dict

import lmdb
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)


def count_images_per_folder(input_root: Path) -> Dict[str, int]:
    """
    Count number of images per top-level folder for one dataset root.
    """
    lmdb_files = list(input_root.rglob("*.lmdb"))
    logger.info(f"[{input_root.name}] Found {len(lmdb_files)} LMDB files")

    folder_counts = defaultdict(int)

    for lmdb_file in tqdm(lmdb_files, desc=f"Processing {input_root.name}"):
        rel_path = lmdb_file.relative_to(input_root)
        folder_name = rel_path.parts[0]

        try:
            env = lmdb.open(
                str(lmdb_file),
                readonly=True,
                readahead=False,
                max_dbs=2,
                lock=False,
            )
            db = env.open_db(key=b"image_data", integerkey=True, create=False)
            txn = env.begin(db=db, write=False)

            image_count = txn.stat(db)["entries"]
            folder_counts[folder_name] += image_count

            env.close()

        except Exception as e:
            logger.error(f"Error processing {lmdb_file}: {e}")

    return dict(folder_counts)


def plot_horizontal_grouped(all_counts: Dict[str, Dict[str, int]]):
    """
    Grouped horizontal barplot:
    For each folder -> 3 horizontal bars (one per dataset)
    """

    datasets = list(all_counts.keys())

    # Collect all unique folder names
    all_folders = sorted(
        {folder for counts in all_counts.values() for folder in counts}
    )

    n_folders = len(all_folders)
    n_datasets = len(datasets)

    # Build matrix: shape (n_datasets, n_folders)
    data_matrix = np.array([
        [all_counts[dataset].get(folder, 0) for folder in all_folders]
        for dataset in datasets
    ])

    fig, ax = plt.subplots(figsize=(12, 0.6 * n_folders + 4))

    bar_height = 0.8 / n_datasets  # total group height = 0.8
    y_positions = np.arange(n_folders)

    for i, dataset in enumerate(datasets):
        offset = (i - (n_datasets - 1) / 2) * bar_height
        ax.barh(
            y_positions + offset,
            data_matrix[i],
            height=bar_height,
            label=dataset
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(all_folders)

    ax.set_xlabel("Number of Images")
    ax.set_title("Image Distribution per Folder (Grouped)")
    ax.legend(title="Dataset", bbox_to_anchor=(1.05, 1), loc="upper left")

    plt.tight_layout()
    plt.savefig("image_distribution_grouped.png")
    plt.close()


def main():
    input_roots = [
        Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data_imagesize/50"),
        Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data_imagesize/100"),
        Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data"),
    ]

    all_counts = {}

    for root in input_roots:
        folder_counts = count_images_per_folder(root)
        all_counts[root.name] = folder_counts

    print("\nImage counts per folder:")
    for dataset, counts in all_counts.items():
        print(f"\nDataset: {dataset}")
        for folder, count in counts.items():
            print(f"  {folder}: {count} images")
    plot_horizontal_grouped(all_counts)


if __name__ == "__main__":
    main()
