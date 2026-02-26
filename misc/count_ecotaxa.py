import logging
import re
from pathlib import Path
from collections import defaultdict
from typing import Dict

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

# Matches: ecotaxa-<device_name>-...
# Device name = first token after "ecotaxa-", up to the next "-"
DEVICE_RE = re.compile(r"^ecotaxa-([^-]+)-")


def extract_device_name(lmdb_path: Path) -> str | None:
    """
    Extract device name from an ecotaxa lmdb filename.

    Example:
        ecotaxa-zooscan-130-images-2258203609923584.lmdb  ->  'zooscan'
        ecotaxa-uvp5-images-1234567890.lmdb               ->  'uvp5'

    Returns None if the filename does not match the expected pattern.
    """
    match = DEVICE_RE.match(lmdb_path.stem)
    if match:
        return match.group(1)
    logger.warning(f"Could not extract device name from: {lmdb_path.name}")
    return None


def count_images_per_device(input_root: Path) -> Dict[str, int]:
    """
    Count the number of images per device name for all lmdb files under input_root.
    Only files whose name starts with 'ecotaxa-' are considered.
    """
    lmdb_files = [
        p for p in input_root.rglob("*.lmdb")
        if p.name.startswith("ecotaxa-")
    ]
    logger.info(f"[{input_root.name}] Found {len(lmdb_files)} ecotaxa LMDB files")

    device_counts: Dict[str, int] = defaultdict(int)

    for lmdb_file in tqdm(lmdb_files, desc=f"Processing {input_root.name}"):
        device = extract_device_name(lmdb_file)
        if device is None:
            continue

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
            env.close()

            device_counts[device] += image_count

        except Exception as e:
            logger.error(f"Error processing {lmdb_file}: {e}")

    return dict(device_counts)


def plot_horizontal_grouped(all_counts: Dict[str, Dict[str, int]]):
    """
    Grouped horizontal bar chart: one group per device, one bar per dataset variant.
    """
    datasets = list(all_counts.keys())
    all_devices = sorted(
        {device for counts in all_counts.values() for device in counts}
    )

    n_devices = len(all_devices)
    n_datasets = len(datasets)

    data_matrix = np.array([
        [all_counts[ds].get(device, 0) for device in all_devices]
        for ds in datasets
    ])

    fig, ax = plt.subplots(figsize=(12, max(4, 0.7 * n_devices + 3)))

    bar_height = 0.8 / n_datasets
    y_positions = np.arange(n_devices)

    colors = plt.cm.tab10.colors
    for i, dataset in enumerate(datasets):
        offset = (i - (n_datasets - 1) / 2) * bar_height
        bars = ax.barh(
            y_positions + offset,
            data_matrix[i],
            height=bar_height,
            label=dataset,
            color=colors[i % len(colors)],
        )
        # Annotate bar values
        for bar in bars:
            w = bar.get_width()
            if w > 0:
                ax.text(
                    w + max(data_matrix.max() * 0.005, 1),
                    bar.get_y() + bar.get_height() / 2,
                    f"{int(w):,}",
                    va="center",
                    fontsize=7,
                )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(all_devices, fontsize=10)
    ax.set_xlabel("Number of Images")
    ax.set_title("Image Count per Device (Grouped by Dataset Variant)")
    ax.legend(title="Dataset", bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))

    plt.tight_layout()
    out_path = "image_distribution_by_device.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    logger.info(f"Plot saved to {out_path}")


def main():
    input_roots = [
        Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data_imagesize/50/EcoTaxa"),
        Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data_imagesize/100/EcoTaxa"),
        Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data/EcoTaxa"),
    ]

    all_counts: Dict[str, Dict[str, int]] = {}

    for root in input_roots:
        if not root.exists():
            logger.warning(f"Root does not exist, skipping: {root}")
            continue
        device_counts = count_images_per_device(root)
        all_counts[root.name] = device_counts

    print("\n=== Image counts per device ===")
    for dataset, counts in all_counts.items():
        print(f"\nDataset: {dataset}")
        for device, count in sorted(counts.items()):
            print(f"  {device:<20} {count:>10,} images")

    if all_counts:
        plot_horizontal_grouped(all_counts)


if __name__ == "__main__":
    main()