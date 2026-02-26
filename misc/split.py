import os
import shutil
import pandas as pd
from pathlib import Path
from tqdm import tqdm

def split_imagefolder(csv_path, source_root, output_root):
    """
    Splits an ImageFolder dataset into train/val/test based on a CSV.

    Args:
        csv_path (str): Path to the CSV file.
        source_root (str): The root directory where current images are stored.
        output_root (str): The root directory where the new split dataset will be created.
    """

    df = pd.read_csv(csv_path)

    if not {'set', 'img_path'}.issubset(df.columns):
        raise ValueError("CSV must contain 'set' and 'img_path' columns.")

    print(f"Processing {len(df)} images...")

    for _, row in tqdm(df.iterrows(), total=len(df)):
        subset = row['set']    
        rel_path = row['img_path']
        
        src_file = Path(source_root) / rel_path

        path_parts = Path(rel_path).parts

        if len(path_parts) >= 2:
            class_name = path_parts[-2] 
            file_name = path_parts[-1]
        else:
            print(f"Skipping ambiguous path: {rel_path}")
            continue


        dest_dir = Path(output_root) / subset / class_name
        dest_file = dest_dir / file_name

        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            
            if src_file.exists():
                shutil.copy2(src_file, dest_file)
            else:
                print(f"Warning: Source file not found: {src_file}")
                
        except Exception as e:
            print(f"Error processing {src_file}: {e}")

    print("Done! Dataset split successfully.")

CSV_FILE = '/fast/project/HFMI_AqQua/masterthesis_nick/labeld/labeld/ZooCamNet/taxa.csv'
SOURCE_DIR = '/fast/project/HFMI_AqQua/masterthesis_nick/labeld/labeld/ZooCamNet'      
OUTPUT_DIR = '/fast/project/HFMI_AqQua/masterthesis_nick/labeld/labeld/ZooCamNet/splits'        

if __name__ == "__main__":
    split_imagefolder(CSV_FILE, SOURCE_DIR, OUTPUT_DIR)