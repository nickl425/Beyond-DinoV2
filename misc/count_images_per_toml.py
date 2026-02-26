import logging
import lmdb
import tomllib  # Use 'import tomli as tomllib' if on Python < 3.11
from pathlib import Path
from collections import defaultdict
from typing import Dict
from tqdm import tqdm

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)

def get_dataset_name_from_toml(lmdb_path: Path) -> str:
    """
    Looks for image-set.toml in the same directory as the LMDB file
    and extracts the dataset_name.
    """
    toml_path = lmdb_path.parent / "image-set.toml"
    if not toml_path.exists():
        return "Unknown_Dataset"
    
    try:
        with open(toml_path, "rb") as f:
            config = tomllib.load(f)
            # Accessing: config["meta"]["image-set-name"]
            return config.get("meta", {}).get("image-set-name", "Unnamed_Dataset")
    except Exception as e:
        logger.warning(f"Could not parse TOML at {toml_path}: {e}")
        return "Error_Parsing_TOML"

def count_images_by_toml_metadata(input_root: Path) -> Dict[str, int]:
    """
    Count images grouping by the name found in image-set.toml, 
    excluding EcoTaxa paths.
    """
    # Find all LMDBs, but filter out 'EcoTaxa' immediately
    lmdb_files = [
        p for p in input_root.rglob("*.lmdb") 
        if "EcoTaxa" not in p.parts
    ]
    
    logger.info(f"[{input_root.name}] Found {len(lmdb_files)} valid LMDB files (excluded EcoTaxa)")

    dataset_counts = defaultdict(int)

    for lmdb_file in tqdm(lmdb_files, desc=f"Processing {input_root.name}"):
        # 1. Get the unique name from the TOML
        ds_name = get_dataset_name_from_toml(lmdb_file)

        try:
            # 2. Extract count from LMDB
            env = lmdb.open(
                str(lmdb_file),
                readonly=True,
                readahead=False,
                max_dbs=2,
                lock=False,
            )
            # Note: integerkey=True based on your previous implementation
            db = env.open_db(key=b"image_data", integerkey=True, create=False)
            
            with env.begin(db=db) as txn:
                image_count = txn.stat()["entries"]
                dataset_counts[ds_name] += image_count

            env.close()

        except Exception as e:
            logger.error(f"Error processing {lmdb_file}: {e}")

    return dict(dataset_counts)

# ... (Keep your plot_horizontal_grouped function as is) ...

def main():
    input_roots = [
        Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data_imagesize/50"),
        Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data_imagesize/100"),
        Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data"),
    ]

    all_results = {}

    for root in input_roots:
        if root.exists():
            counts = count_images_by_toml_metadata(root)
            all_results[root.name] = counts
        else:
            logger.error(f"Root path does not exist: {root}")

    # Output results
    for root_name, counts in all_results.items():
        print(f"\nSource: {root_name}")
        for ds_name, count in counts.items():
            print(f"  {ds_name}: {count} images")

if __name__ == "__main__":
    main()