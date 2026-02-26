import os
import shutil
import re

# Configuration
ROOT_DIR = "/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data/EcoTaxa/"
TARGET_FILE = "image-set.toml"

def get_num_items(content):
    """
    Extracts the image-set-num-items value using regex to be flexible 
    with spacing or formatting.
    """
    match = re.search(r'image-set-num-items\s*=\s*(\d+)', content)
    if match:
        return int(match.group(1))
    return None

def cleanup_empty_sets():
    folders_to_delete = []
    
    print(f"Scanning {ROOT_DIR} for empty image sets...")

    for root, dirs, files in os.walk(ROOT_DIR):
        if TARGET_FILE in files:
            file_path = os.path.join(root, TARGET_FILE)
            
            try:
                with open(file_path, 'r') as f:
                    content = f.read()
                    
                    # Check 1: Is the conversion completed?
                    completed = "image-set-conversion-completed" in content
                    
                    # Check 2: Is the item count zero?
                    num_items = get_num_items(content)
                    
                    if completed and num_items == 0:
                        folders_to_delete.append(root)
                    elif completed and num_items is not None and num_items > 0:
                        # Optional: log skipped folders that actually have data
                        pass 
            except Exception as e:
                print(f"Error reading {file_path}: {e}")

    if not folders_to_delete:
        print("No completed folders with 0 items found.")
        return

    print(f"\nFound {len(folders_to_delete)} folders marked for deletion (Conversion Complete & 0 Items).")
    print("Folders to be deleted:")
    for folder in folders_to_delete:
        print(f" - {folder}")
    
    # Final Confirmation
    confirm = input("Confirm permanent deletion of these folders? (type 'yes'): ")
    
    if confirm.lower() == 'yes':
        for folder in folders_to_delete:
            try:
                shutil.rmtree(folder)
                print(f"Successfully removed: {folder}")
            except Exception as e:
                print(f"Failed to remove {folder}: {e}")
    else:
        print("Cleanup aborted.")

if __name__ == "__main__":
    cleanup_empty_sets()