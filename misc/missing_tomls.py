import os

# Configuration: Update this to your main directory path
root_directory = '/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data/EcoTaxa'

# The TOML template with placeholders
toml_template = """[meta]
image-set-name = "{folder_name}"
image-set-handle = "TODO"
image-set-external-contact = "ankita.vaswani@hereon.de"
image-set-internal-contact = "ankita.vaswani@hereon.de"
image-copyright = "Ankita Vaswani"
image-set-sensor = "CPICS-6MP"
image-set-sensor-family = "CPICS"
image-set-download-date = 2025-01-15
image-set-uuid = "2bb5b4918d0451e79512632740488206"
image-set-num-items = 90196338

[meta.image-set-channels]
0 = "red"
1 = "green"
2 = "blue"
"""

def fix_missing_tomls(root_path):
    count = 0
    for dirpath, dirnames, filenames in os.walk(root_path):
        # Check if the current directory contains any LMDB files/folders
        # Adjust 'lmdb' check if your files have a specific extension
        has_lmdb = any('lmdb' in f.lower() for f in filenames + dirnames)
        
        if has_lmdb:
            toml_path = os.path.join(dirpath, 'image-set.toml')
            
            # If the TOML doesn't exist, create it
            if not os.path.exists(toml_path):
                folder_name = os.path.basename(dirpath)
                
                with open(toml_path, 'w') as f:
                    f.write(toml_template.format(folder_name=folder_name))
                
                print(f"Created: {toml_path}")
                count += 1

    print(f"\nTask complete. Total files created: {count}")

if __name__ == "__main__":
    fix_missing_tomls(root_directory)