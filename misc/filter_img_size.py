import logging
import shutil
from pathlib import Path
import os
import math

import numpy as np
import lmdb
import blosc2
from tqdm import tqdm

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', datefmt='%H:%M:%S')

def filter_and_save_lmdb(
    input_lmdb_files: list[Path],
    input_root: Path,
    output_root: Path,
    min_width: int = 50,
    min_height: int = 50,
    initial_map_size: int = 1 << 30,  # default 1 GiB (choose reasonable default)
    map_size_headroom: float = 1.2,   # allocate 10% headroom over observed bytes
    batch_size: int = 1024,           # commit every N puts
):
    """
    Read images from input LMDB files, filter by size, and save to new LMDB files.
    Avoid allocating huge files by estimating map_size and growing on MapFullError.
    """

    for lmdb_file in input_lmdb_files:
        rel_path = lmdb_file.relative_to(input_root)
        output_lmdb_path = output_root / rel_path
        
        if output_lmdb_path.exists():
            logger.info(f"SKIPPING: {lmdb_file.name} (Output already exists)")
            continue
            
        logger.info(f"Processing {lmdb_file}")

        output_lmdb_path.parent.mkdir(parents=True, exist_ok=True)

        temp_output_path = output_lmdb_path.with_name(f"{output_lmdb_path.name}.tmp")
        if temp_output_path.exists():
            shutil.rmtree(temp_output_path)

        # Open input LMDB read-only
        input_env = lmdb.open(
            str(lmdb_file),
            readonly=True,
            readahead=False,
            max_dbs=2,
            lock=False,
        )
        input_db = input_env.open_db(key=b"image_data", integerkey=True, create=False)

        # 1) Quick scan to estimate total bytes (so we don't preallocate 1TB).
        total_input_bytes = 0
        total_entries = 0
        with input_env.begin(db=input_db, write=False) as scan_txn:
            with scan_txn.cursor(db=input_db) as cursor:
                for _, val in cursor:
                    total_input_bytes += len(val)
                    total_entries += 1

        logger.info(f"Total images: {total_entries}, total bytes (raw values): {total_input_bytes}")

        # Choose a map_size: use max(initial_map_size, estimated_input_bytes * headroom)
        estimated_map_size = max(initial_map_size, int(total_input_bytes * map_size_headroom))
        # Make it a multiple of 1 MiB for cleanliness
        estimated_map_size = ((estimated_map_size + (1 << 20) - 1) // (1 << 20)) * (1 << 20)

        logger.info(f"Using initial estimated map_size = {estimated_map_size} bytes")

        # Create output LMDB at temp path
        output_env = lmdb.open(
            str(temp_output_path),
            map_size=estimated_map_size,
            max_dbs=2,
            writemap=False,   # writemap=True is fine too, but doesn't avoid preallocation
        )
        output_db = output_env.open_db(key=b"image_data", integerkey=True, create=True)

        kept_count = 0
        filtered_count = 0
        output_key = 0
        ops_in_txn = 0
        txn_start_key = 0

        try:
            # We'll iterate input again and write to output in batches.
            with input_env.begin(db=input_db, write=False) as input_txn:
                with input_txn.cursor(db=input_db) as cursor:
                    # start a write transaction
                    output_txn = output_env.begin(write=True, db=output_db)
                    txn_start_key = output_key
                    try:
                        for input_key, value in tqdm(cursor, total=total_entries, desc=f"Filtering {lmdb_file.name}"):
                            # input_key may be sparse (original dataset keys). We ignore it here
                            # and reindex output to a dense 0..(N-1) range to avoid holes.
                            # Make a safe copy of the value bytes before decode/write; LMDB buffer views
                            # can become invalid after the read txn ends.
                            value_bytes = bytes(value)

                            blosc2_array = blosc2.ndarray_from_cframe(value_bytes, copy=True)

                            # Convert to numpy to check dimensions (matches your dataloader logic)
                            image_array = np.asarray(blosc2_array)
                            
                            if image_array.ndim == 3 and image_array.shape[0] == 1:
                                image_array = image_array.squeeze(0)  # remove channel dim if it's 1
                            height, width = image_array.shape[:2]

                            if width >= min_width and height >= min_height:
                                # Try to put, if MapFull occurs we'll handle it
                                try:
                                    output_txn.put(output_key, value_bytes, db=output_db)
                                    output_key += 1
                                    kept_count += 1
                                    ops_in_txn += 1
                                except lmdb.MapFullError:
                                    output_txn.abort()
                                    # Roll back key counter and kept_count to start of this txn
                                    kept_count -= (output_key - txn_start_key)
                                    output_key = txn_start_key
                                    ops_in_txn = 0

                                    current_map = output_env.info()['map_size']
                                    new_map = max(current_map * 2, int(current_map + len(value) * batch_size))
                                    new_map = ((new_map + (1 << 20) - 1) // (1 << 20)) * (1 << 20)
                                    logger.warning(f"MapFullError: increasing map_size from {current_map} to {new_map}")
                                    output_env.set_mapsize(new_map)

                                    output_txn = output_env.begin(write=True, db=output_db)
                                    txn_start_key = output_key  # <-- snapshot the new txn start
                                    output_txn.put(np.uint64(output_key), value, db=output_db)
                                    output_key += 1
                                    kept_count += 1
                                    ops_in_txn = 1

                                # And after each successful commit:
                                if ops_in_txn >= batch_size:
                                    output_txn.commit()
                                    output_txn = output_env.begin(write=True, db=output_db)
                                    txn_start_key = output_key   # <-- snapshot after commit
                                    ops_in_txn = 0
                            else:
                                filtered_count += 1

                        # commit any remaining writes
                        if output_txn:
                            output_txn.commit()

                    except Exception:
                        # ensure any open write txn is aborted on failure
                        try:
                            output_txn.abort()
                        except Exception:
                            pass
                        raise

        except Exception as e:
            logger.error(f"Error processing {lmdb_file}: {e}")
            input_env.close()
            output_env.close()
            if temp_output_path.exists():
                shutil.rmtree(temp_output_path)
            raise e

        input_env.close()
        output_env.close()

        # Validation: output LMDB keys should be dense 0..(kept_count-1)
        with lmdb.open(
            str(temp_output_path),
            readonly=True,
            readahead=False,
            max_dbs=2,
            lock=False,
        ) as check_env:
            check_db = check_env.open_db(key=b"image_data", integerkey=True, create=False)
            with check_env.begin(db=check_db, write=False) as check_txn:
                with check_txn.cursor(db=check_db) as check_cursor:
                    if check_cursor.first():
                        first_key = int.from_bytes(check_cursor.key(), byteorder="little")
                        check_cursor.last()
                        last_key = int.from_bytes(check_cursor.key(), byteorder="little")
                        entries = check_txn.stat(check_db)["entries"]

                        if first_key != 0 or last_key != kept_count - 1 or entries != kept_count:
                            raise RuntimeError(
                                f"Filtered LMDB has non-dense keys: first={first_key}, last={last_key}, entries={entries}, kept_count={kept_count}"
                            )

        logger.info(f"Renaming temp file to: {output_lmdb_path}")
        temp_output_path.rename(output_lmdb_path)

        logger.info(f"Finished {lmdb_file.name}")
        logger.info(f"  Kept: {kept_count}")
        logger.info(f"  Filtered: {filtered_count}")



def copy_toml_files(input_root: Path, output_root: Path):
    toml_files = list(input_root.rglob("*.toml"))
    logger.info(f"Checking {len(toml_files)} .toml files")

    for toml_file in toml_files:
        rel_path = toml_file.relative_to(input_root)
        target_path = output_root / rel_path
        
        if target_path.exists():
            continue
            
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(toml_file, target_path)


def main():
    input_root = Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data")
    output_root = Path(
        "/fast/project/HFMI_AqQua/masterthesis_nick/data_imagesize/50"
    )

    lmdb_files = [
        p for p in input_root.rglob("*.lmdb") 
        if "EcoTaxa" not in p.parts
    ]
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