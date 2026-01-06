import logging
import shutil
import math
import os
from pathlib import Path
import lmdb
import numpy as np
from tqdm import tqdm

# Set up logging
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# Constants
TARGET_TOTAL_IMAGES = 10_000_000
MAP_SIZE = 1099511627776 * 2  # 2TB (Increased just in case)
MAX_DBS = 10  # Increase if you have more named databases

def get_lmdb_entries_count(lmdb_path: Path) -> int:
        input_env = lmdb.open(
            str(lmdb_path),
            readonly=True,
            readahead=False,
            max_dbs=MAX_DBS,  # FIXED: Added max_dbs
            lock=False,
        )
        input_db = input_env.open_db(key=b"image_data", integerkey=True, create=False)
        input_txn = input_env.begin(db=input_db, write=False)
        
        total_images = input_txn.stat(input_db)["entries"]
        input_env.close()
        print(f"Found {total_images} images in {lmdb_path}")
        return total_images

def copy_lmdb_subset(
    input_path: Path, 
    output_path: Path, 
    limit: int, 
    mode: str = "uniform",
    total_entries: int = 0
):
    """
    Reads from input LMDB folder and writes 'limit' entries to output LMDB folder.
    """
    # Create the output directory (e.g. name.lmdb/)
    output_path.mkdir(parents=True, exist_ok=True)

    input_env = lmdb.open(str(input_path), readonly=True, subdir=True, lock=False, max_dbs=MAX_DBS)
    
    try:
        
        # --- Index Selection Logic ---
        if total_entries <= limit:
            indices_to_keep = set(range(total_entries))
            print(total_entries, limit)
        else:
            if mode == "random":
                selection = np.random.choice(total_entries, size=limit, replace=False)
                selection.sort()
                indices_to_keep = set(selection)
                print(total_entries, limit)
            else:
                # Uniform
                selection = np.linspace(0, total_entries - 1, limit, dtype=int)
                indices_to_keep = set(selection)
                print(total_entries, limit)

        logger.info(f"Processing {input_path.name}: Keeping {len(indices_to_keep)}/{total_entries} images ({mode})")

        # --- Writing Logic ---
        # FIXED: Added max_dbs parameter
        output_env = lmdb.open(str(output_path), map_size=MAP_SIZE, subdir=True, writemap=True, max_dbs=MAX_DBS)
        input_db = input_env.open_db(key=b"image_data", integerkey=True, create=False)
        output_db = output_env.open_db(key=b"image_data", integerkey=True, create=True)
        
        written_count = 0
        current_index = 0
        
        with input_env.begin(db=input_db, write=False) as input_txn:
            with output_env.begin(db=output_db, write=True) as output_txn:
                cursor = input_txn.cursor()
                
                for key, value in tqdm(cursor, total=total_entries, desc=f"Sampling {input_path.name}", mininterval=2.0):
                    if current_index in indices_to_keep:
                        # Re-keying to ensure continuous 0..N indices in output
                        output_txn.put(np.uint64(written_count).tobytes(), value, db=output_db)
                        written_count += 1
                    current_index += 1
                    
        output_env.close()

    except Exception as e:
        logger.error(f"Error processing {input_path}: {e}")
        # Cleanup incomplete folder
        if output_path.exists():
            shutil.rmtree(output_path)
        raise  # Re-raise to see full traceback
    finally:
        input_env.close()

def process_project(project_folder: Path, output_root: Path):
    """
    Analyzes project, estimates size, and slices if > 100M.
    """
    # Use glob to find directories ending in .lmdb
    lmdb_dirs = sorted([p for p in project_folder.glob("*.lmdb") if p.is_dir()])
    
    if not lmdb_dirs:
        logger.warning(f"No LMDB folders found in {project_folder}")
        return

    num_lmdbs = len(lmdb_dirs)
    total_images = 0
    counts = []
    min_lmdb_size = float('inf')
    for lmdb_file in lmdb_dirs:
        count = get_lmdb_entries_count(lmdb_file)
        counts.append(count)
        total_images += count
        if count < min_lmdb_size:
            min_lmdb_size = count

    estimated_total = total_images
    
    # Path Setup
    # Assumed structure: .../DeviceName/ProjectName
    device_name = project_folder.parent.name
    project_name = project_folder.name
    project_output_dir = output_root / device_name / project_name
    project_output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Project: {project_name} | Sub-DBs: {num_lmdbs} | Est. Total: {estimated_total:,}")

    if estimated_total > TARGET_TOTAL_IMAGES:
        # --- CASE A: Downsample ---
        limit_per_lmdb = math.ceil(TARGET_TOTAL_IMAGES / num_lmdbs)
        
        if limit_per_lmdb > min_lmdb_size:
            for idx, lmdb_dir in enumerate(lmdb_dirs):
                output_dir = project_output_dir / lmdb_dir.name
                if output_dir.exists():
                    logger.info(f"Skipping {output_dir.name}, exists.")
                    continue
                
                copy_lmdb_subset(lmdb_dir, output_dir, limit_per_lmdb, mode="uniform", total_entries=counts[idx])


        else: 
            logger.info(f"  -> Total > Threshold. Slicing to {limit_per_lmdb} per DB.")
            
            for lmdb_dir in lmdb_dirs:
                output_dir = project_output_dir / lmdb_dir.name
                if output_dir.exists():
                    logger.info(f"Skipping {output_dir.name}, exists.")
                    continue
                
                copy_lmdb_subset(lmdb_dir, output_dir, limit_per_lmdb, mode="uniform", total_entries=counts[idx])
            
    else:
        # --- CASE B: Keep All (Copy Directory) ---
        logger.info(f"  -> Total < Threshold. Copying folders directly.")
        
        for lmdb_dir in tqdm(lmdb_dirs, desc=f"Copying {project_name}"):
            output_dir = project_output_dir / lmdb_dir.name
            if output_dir.exists():
                continue
            
            # copytree is required because input is a directory
            shutil.copytree(lmdb_dir, output_dir, dirs_exist_ok=True)

def main():
    # Update your paths here
    input_root = Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data") 
    output_root = Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_balanced")
    
    if not input_root.exists():
        logger.error(f"Input folder does not exist: {input_root}")
        return

    # Iterate Devices
    device_folders = [f for f in input_root.iterdir() if f.is_dir()]
    
    for device_folder in device_folders:
        # Iterate Projects
        project_folders = [p for p in device_folder.iterdir() if p.is_dir()]
        
        for project in project_folders:
            process_project(project, output_root)

if __name__ == "__main__":
    main()