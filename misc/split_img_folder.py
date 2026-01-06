import os
import shutil
import numpy as np
from torchvision.datasets import ImageFolder
from sklearn.model_selection import train_test_split

SOURCE_DIR = '/p/project1/hai_aqqua/lechtenboerger1/benchmark_datasets/ZooScanNet/imgs' 

TRAIN_DIR = '/p/project1/hai_aqqua/lechtenboerger1/benchmark_datasets/ZooScanNet/train_split'
TEST_DIR = '/p/project1/hai_aqqua/lechtenboerger1/benchmark_datasets/ZooScanNet/test_split'

def create_splits():
    dataset = ImageFolder(root=SOURCE_DIR)
    
    print(f"Found {len(dataset)} images belonging to {len(dataset.classes)} classes.")

    train_indices, test_indices = train_test_split(
        np.arange(len(dataset)),
        test_size=0.2,
        shuffle=True,
        stratify=dataset.targets, 
        random_state=42
    )

    print(f"Split created: {len(train_indices)} train images, {len(test_indices)} test images.")

    def save_split(indices, output_dir):
        for idx in indices:
            filepath, class_index = dataset.samples[idx]
            class_name = dataset.classes[class_index]
            dest_folder = os.path.join(output_dir, class_name)
            os.makedirs(dest_folder, exist_ok=True)
            filename = os.path.basename(filepath)
            shutil.copy(filepath, os.path.join(dest_folder, filename))

    print("Copying training files...")
    save_split(train_indices, TRAIN_DIR)
    print("Copying testing files...")
    save_split(test_indices, TEST_DIR)
    print("Done! Splits saved.")

if __name__ == "__main__":
    create_splits()