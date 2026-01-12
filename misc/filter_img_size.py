import logging
import shutil
from pathlib import Path

import numpy as np
import lmdb
import blosc2
from tqdm import tqdm

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def filter_and_save_lmdb(
    input_lmdb_files: list[Path],
    input_root: Path,
    output_root: Path,
    min_width: int = 50,
    min_height: int = 50,
    map_size: int = 1099511627776,  # 1TB
):
    """
    Read images from input LMDB files, filter by size, and save to new LMDB files
    while preserving folder structure and copying .toml files.
    """

    for lmdb_file in input_lmdb_files:
        logger.info(f"Processing {lmdb_file}")

        # Recreate relative folder structure
        rel_path = lmdb_file.relative_to(input_root)
        output_lmdb_path = output_root / rel_path
        output_lmdb_path.parent.mkdir(parents=True, exist_ok=True)

        # Open input LMDB
        input_env = lmdb.open(
            str(lmdb_file),
            readonly=True,
            readahead=False,
            max_dbs=2,
            lock=False,
        )
        input_db = input_env.open_db(key=b"image_data", integerkey=True, create=False)
        input_txn = input_env.begin(db=input_db, write=False)

        total_images = input_txn.stat(input_db)["entries"]
        logger.info(f"Total images: {total_images}")

        # Create output LMDB
        output_env = lmdb.open(
            str(output_lmdb_path),
            map_size=map_size,
            max_dbs=2,
            writemap=True,
        )
        output_db = output_env.open_db(key=b"image_data", integerkey=True, create=True)

        kept_count = 0
        filtered_count = 0
        output_key = 0

        with output_env.begin(db=output_db, write=True) as output_txn:
            with input_txn.cursor(db=input_db) as cursor:
                for _, value in tqdm(
                    cursor,
                    total=total_images,
                    desc=f"Filtering {lmdb_file.name}",
                ):
                    blosc2_array = blosc2.ndarray_from_cframe(value, copy=False)
                    height, width = blosc2_array.shape[:2]

                    if width >= min_width and height >= min_height:
                        output_txn.put(np.uint64(output_key), value, db=output_db)
                        output_key += 1
                        kept_count += 1
                    else:
                        filtered_count += 1

        input_env.close()
        output_env.close()

        logger.info(f"Finished {lmdb_file.name}")
        logger.info(f"  Kept: {kept_count}")
        logger.info(f"  Filtered: {filtered_count}")
        logger.info(f"  Saved to: {output_lmdb_path}")


def copy_toml_files(input_root: Path, output_root: Path):
    """
    Copy all .toml files while preserving directory structure.
    """
    toml_files = list(input_root.rglob("*.toml"))
    logger.info(f"Copying {len(toml_files)} .toml files")

    for toml_file in toml_files:
        rel_path = toml_file.relative_to(input_root)
        target_path = output_root / rel_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(toml_file, target_path)


def main():
    input_root = Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data")
    output_root = Path(
        "/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data_imagesize/50"
    )

    lmdb_files = list(input_root.rglob("*.lmdb"))
    logger.info(f"Found {len(lmdb_files)} LMDB files")

    filter_and_save_lmdb(
        input_lmdb_files=lmdb_files,
        input_root=input_root,
        output_root=output_root,
        min_width=50,
        min_height=50,
    )

    copy_toml_files(input_root, output_root)

    logger.info("Done!")


if __name__ == "__main__":
    main()
