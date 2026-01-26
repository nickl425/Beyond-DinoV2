import logging
from pathlib import Path
from collections import defaultdict

import lmdb
import blosc2
from tqdm import tqdm

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)


def count_images_per_folder(input_root: Path):
    """
    Count the global amount of images per folder.
    Reads from LMDB files and outputs image counts.
    """
    
    lmdb_files = list(input_root.rglob("*.lmdb"))
    logger.info(f"Found {len(lmdb_files)} LMDB files")
    
    folder_counts = defaultdict(int)
    total_images = 0
    
    for lmdb_file in tqdm(lmdb_files, desc="Processing LMDB files"):
        # Get the relative path to identify the folder
        rel_path = lmdb_file.relative_to(input_root)
        folder_name = str(rel_path.parent)
        
        try:
            # Open LMDB
            env = lmdb.open(
                str(lmdb_file),
                readonly=True,
                readahead=False,
                max_dbs=2,
                lock=False,
            )
            db = env.open_db(key=b"image_data", integerkey=True, create=False)
            txn = env.begin(db=db, write=False)
            
            # Count images in this LMDB file
            image_count = txn.stat(db)["entries"]
            folder_counts[folder_name] += image_count
            total_images += image_count
            
            env.close()
            
        except Exception as e:
            logger.error(f"Error processing {lmdb_file}: {e}")
    
    # Output results
    logger.info("\n" + "="*60)
    logger.info("IMAGE COUNT PER FOLDER")
    logger.info("="*60)
    
    sorted_folders = sorted(folder_counts.items(), key=lambda x: x[1], reverse=True)
    
    for folder, count in sorted_folders:
        logger.info(f"{folder}: {count:,} images")
    
    logger.info("="*60)
    logger.info(f"TOTAL: {total_images:,} images across {len(folder_counts)} folders")
    logger.info("="*60)
    
    return folder_counts, total_images


def main():
    input_root = Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data/EcoTaxa")
    
    folder_counts, total_images = count_images_per_folder(input_root)
    print(folder_counts)
    print(f"Total images: {total_images}")


if __name__ == "__main__":
    main()
