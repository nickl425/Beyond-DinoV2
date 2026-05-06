
"""
Visualize images from a dataloader in a dense PDF grid.

- True square tiling (no distortion, no padding gaps)
- Fixed number of columns (default: 8)
- Rows automatically computed to maximize page usage
- Optional title
- Minimal / controllable gap
- Support for both LMDB datasets and image folders with random sampling

Usage:
    # Using LMDB dataset (default):
    python plot_batch.py --output images.pdf --gap 0.5 --title
    
    # Using image folder with random sampling:
    python plot_batch.py --dataset-type folder --image-folder /path/to/images --output images.pdf --title
"""

import argparse
import io
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, Dataset
from torchvision.transforms import v2
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from PIL import Image
from tqdm import tqdm

from aqqua_pytorch_lmdb_dataloader_dev import (
    AqQuaDatasetIterable3,
    make_aqqua_dataloader,
)


# ── helpers ────────────────────────────────────────────────────────────────

def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    arr = t.detach().cpu().numpy()
    if arr.shape[0] == 1:
        arr = np.repeat(arr, 3, axis=0)
    arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(arr.transpose(1, 2, 0))


def pil_to_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90, optimize=True)
    return buf.getvalue()


class ImageFolderDataset(Dataset):
    """Simple dataset that loads images from a folder recursively."""
    
    IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    
    def __init__(self, folder_path, transform=None):
        self.folder_path = Path(folder_path)
        self.transform = transform
        
        # Recursively find all image files
        self.image_paths = []
        for ext in self.IMAGE_EXTENSIONS:
            self.image_paths.extend(self.folder_path.rglob(f'*{ext}'))
            self.image_paths.extend(self.folder_path.rglob(f'*{ext.upper()}'))
        
        self.image_paths = sorted(list(set(self.image_paths)))  # Remove duplicates
        
        if not self.image_paths:
            raise ValueError(f"No images found in {folder_path}")
        
        print(f"Found {len(self.image_paths)} images in {folder_path}")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]

        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        else:
            # Default conversion to tensor
            img = v2.ToTensor()(img)
        
        return img



# ── main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="FullDataset.pdf")
    parser.add_argument("--gap", type=float, default=0.5,
                        help="Gap between images (points)")
    parser.add_argument("--title", action="store_true",
                        help="Draw title on each page")
    parser.add_argument("--cols", type=int, default=8,
                        help="Number of columns")
    parser.add_argument("--dataset-type", choices=["lmdb", "folder"], default="lmdb",
                        help="Dataset type: 'lmdb' for LMDB files or 'folder' for image folder")
    parser.add_argument("--image-folder", type=str, default=None,
                        help="Path to image folder (required if --dataset-type is 'folder')")
    args = parser.parse_args()

    # ── pre-calculate layout to determine how many images fit on one page ────

    #seed
    np.random.seed(42)
    torch.manual_seed(42)

    PAGE_W, PAGE_H = A4
    cols = args.cols
    GAP = args.gap
    TITLE_H = 30 if args.title else 0

    usable_w = PAGE_W - (cols - 1) * GAP
    usable_h = PAGE_H - TITLE_H
    cell_size = int(usable_w / cols)
    rows = int((usable_h + GAP) // (cell_size + GAP))
    per_page = cols * rows

    print(f"Layout: {cols} cols × {rows} rows → {per_page} images/page")

    # ── dataset ─────────────────────────────────────────────────────────────
    transform = v2.Compose([
        v2.ToTensor(),
        v2.RGB(),
        v2.RandomResizedCrop(224, scale=(0.9, 1.0)),
    ])

    if args.dataset_type == "lmdb":
        lmdb_files = [
            p for p in Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data/EcoTaxa").rglob("*.lmdb")
            #if "EcoTaxa" not in p.parts
        ]

        dataset = AqQuaDatasetIterable3(
            lmdb_files=lmdb_files,
            read_multiple=2,
            transform=transform,
            normalize=True,
        )

        def collate(batch):
            return batch

        dataloader = make_aqqua_dataloader(
            dataset=dataset,
            batch_size=256,
            num_workers=8,
            collate_fn=collate,
        )
    
    elif args.dataset_type == "folder":
        if not args.image_folder:
            parser.error("--image-folder is required when --dataset-type is 'folder'")
        
        dataset = ImageFolderDataset(args.image_folder, transform=transform)
        
        # Use random sampler with the specified batch size
        sampler = RandomSampler(dataset, num_samples=per_page * 10)  # Load extra to avoid shortage
        dataloader = DataLoader(
            dataset=dataset,
            batch_size=256,
            sampler=sampler,
            num_workers=8,
            collate_fn=lambda batch: batch,
        )
    
    else:
        raise ValueError(f"Unknown dataset type: {args.dataset_type}")

    # ── collect images to fill one page ─────────────────────────────────────
    images = []
    print(f"Collecting {per_page} images to fill one page …")

    with tqdm(total=per_page) as pbar:
        for batch in dataloader:
            for tensor in batch:
                images.append(tensor_to_pil(tensor))
                pbar.update(1)
                if len(images) >= per_page:
                    break
            if len(images) >= per_page:
                break

    n = len(images)
    print(f"Got {n} images — building PDF …")

    # ── layout (correct square packing) ─────────────────────────────────────
    grid_w = cols * cell_size + (cols - 1) * GAP
    grid_h = rows * cell_size + (rows - 1) * GAP
    x_offset = (PAGE_W - grid_w) / 2
    y_offset = (usable_h - grid_h) / 2

    # ── draw ────────────────────────────────────────────────────────────────
    c = canvas.Canvas(args.output, pagesize=A4)

    for idx, img in enumerate(images):
        page_pos = idx % per_page

        # new page
        if page_pos == 0:
            if idx > 0:
                c.showPage()

            if args.title:
                c.setFont("Helvetica-Bold", 16)
                title_text = "EcoTaxa"
                title_width = c.stringWidth(title_text, "Helvetica-Bold", 16)
                x_center = (PAGE_W - title_width) / 2
                c.drawString(x_center, PAGE_H - 25, title_text)

        col = page_pos % cols
        row = page_pos // cols

        x = x_offset + col * (cell_size + GAP)
        y = PAGE_H - TITLE_H - y_offset - (row + 1) * cell_size - row * GAP

        # enforce exact square (no thumbnail!)
        img = img.convert("RGB")
        img = img.resize((cell_size, cell_size), Image.Resampling.LANCZOS)

        ir = ImageReader(io.BytesIO(pil_to_bytes(img)))
        c.drawImage(
            ir,
            x,
            y,
            width=cell_size,
            height=cell_size,
            mask=None
        )

    c.save()

    print(f"Saved → {args.output}")


if __name__ == "__main__":
    main()
