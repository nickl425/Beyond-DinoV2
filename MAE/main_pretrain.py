import argparse
import datetime
from html import parser
import json
import numpy as np
import os
import random
import time
from pathlib import Path
import torchvision.utils as vutils
import math

import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torchvision.io import ImageReadMode
import timm
import wandb
#assert timm.__version__ == "0.3.2"  # version check
import timm.optim as optim_factory

import util.misc as misc
from util.misc import NativeScalerWithGradNormCount as NativeScaler
from util.datasets import build_dataset
from util.config import ImageConfig
import models_mae

from engine_pretrain import train_one_epoch
from aqqua_pytorch_lmdb_dataloader import make_aqqua_dataloader, AqQuaDatasetMap, AqQuaSampler, AqQuaDatasetIterableNew
from aqqua_transforms import create_torchvision_compose
from PIL import Image as PILImage
from reportlab.lib.pagesizes import landscape, A3
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Image as RLImage, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
import io


def get_args_parser():
    parser = argparse.ArgumentParser('MAE pre-training', add_help=False)
    parser.add_argument('--batch_size', default=64, type=int,
                        help='Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus')
    parser.add_argument('--epochs', default=400, type=int)
    parser.add_argument('--accum_iter', default=1, type=int,
                        help='Accumulate gradient iterations (for increasing the effective batch size under memory constraints)')

    # Model parameters
    parser.add_argument('--model', default='mae_vit_base_patch16', type=str, metavar='MODEL',
                        help='Name of model to train')

    parser.add_argument('--input_size', default=224, type=int,
                        help='images input size')

    parser.add_argument('--mask_ratio', default=0.75, type=float,
                        help='Masking ratio (percentage of removed patches).')

    parser.add_argument('--norm_pix_loss', action='store_true',
                        help='Use (per-patch) normalized pixels as targets for computing loss')
    parser.set_defaults(norm_pix_loss=False)

    parser.add_argument('--gray_scale', action='store_true',
                        help='Use gray scale images')
    parser.set_defaults(gray_scale=False)

    # Optimizer parameters
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='weight decay (default: 0.05)')

    parser.add_argument('--lr', type=float, default=None, metavar='LR',
                        help='learning rate (absolute lr)')
    parser.add_argument('--blr', type=float, default=1e-3, metavar='LR',
                        help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--min_lr', type=float, default=0., metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0')

    parser.add_argument('--warmup_epochs', type=int, default=40, metavar='N',
                        help='epochs to warmup LR')

    # Dataset parameters
    parser.add_argument('--data_path', default='/datasets01/imagenet_full_size/061417/', type=str,
                        help='dataset path')
    parser.add_argument('--train_dataset', default='train', type=str,)
    parser.add_argument('--eval_dataset', default='val', type=str,)

    parser.add_argument('--output_dir', default='/home/nick.lechtenboerger/Beyond-DinoV2/MAE/output/checkpoints',
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default='/home/nick.lechtenboerger/Beyond-DinoV2/MAE/output/logs',
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='',
                        help='resume from checkpoint (full training checkpoint with decoder)')
    parser.add_argument('--encoder_checkpoint', default='',
                        help='load encoder-only weights (e.g., official MAE checkpoint without decoder)')
    parser.add_argument('--reinit_patch_embed', action='store_true',
                        help='Reinitialize patch embedding weights when loading an encoder checkpoint.')
    parser.set_defaults(reinit_patch_embed=False)
    parser.add_argument('--use_lmdb', action='store_true',
                        help='Use LMDB dataset')
    parser.set_defaults(use_lmdb=True)
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=False)
    parser.add_argument('--cache_dataset', action='store_true',
                        help='Cached dataset')
    parser.set_defaults(cache_dataset=True)
    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')
    
    parser.add_argument('--batches_per_epoch', default=1000000, type=int,
                        help='If set, stop each "epoch" after this many batches.')
    
    parser.add_argument('--no_wandb', action='store_true',
                        help='Disable Weights & Biases logging')
    parser.add_argument('--visualize_and_exit', action='store_true',
                        help='Load checkpoint, visualize one batch of reconstructions, and exit.')
    parser.add_argument('--vis_output_file', type=str, default='reconstruction_normalized2.png',
                        help='File name to save the visualization grid.')
    parser.add_argument(
        "--checkpoint1", default="", type=str,
        help="Path to first model checkpoint for comparison visualisation.",
    )
    parser.add_argument(
        "--checkpoint2", default="", type=str,
        help="Path to second model checkpoint for comparison visualisation.",
    )
    parser.add_argument(
        "--checkpoint1_label", default="Reconstruction 1", type=str,
        help="Display label for checkpoint 1 column.",
    )
    parser.add_argument(
        "--checkpoint2_label", default="Reconstruction 2", type=str,
        help="Display label for checkpoint 2 column.",
    )
    parser.add_argument(
        "--compare_and_exit", action="store_true",
        help="Run dual-checkpoint comparison, save PDF, and exit.",
    )
    parser.add_argument(
        "--num_vis_images", default=8, type=int,
        help="Number of images (rows) in the comparison grid.",
    )
    parser.add_argument(
        "--comparison_pdf", default="comparison.pdf", type=str,
        help="Output path for the comparison PDF.",
    )
    parser.add_argument(
        "--exclude_indices", nargs="*", type=int, default=[],
        help="Indices in the batch to exclude from visualization (0-based).",
    )
    parser.add_argument(
    "--checkpoint1_model", default="vit_base_patch16", type=str,
    help="Model name for checkpoint 1 (e.g. mae_vit_base_patch16). Defaults to --model.",
)
    parser.add_argument(
        "--checkpoint2_model", default="vit_huge_patch14", type=str,
        help="Model name for checkpoint 2 (e.g. mae_vit_huge_patch16).",
    )
    parser.add_argument(
        "--checkpoint3", default="", type=str,
        help="Path to third model checkpoint for comparison visualisation.",
    )
    parser.add_argument(
        "--checkpoint3_label", default="Reconstruction 3", type=str,
        help="Display label for checkpoint 3 column.",
    )
    parser.add_argument(
        "--checkpoint3_model", default="mae_vit_base_patch16", type=str,
        help="Model name for checkpoint 3 (e.g. mae_vit_base_patch16).",
    )
    return parser

def _build_mae_model(model_name, args):
    if model_name not in models_mae.__dict__:
        raise ValueError(f"Unknown MAE model: {model_name}")
    return models_mae.__dict__[model_name](norm_pix_loss=args.norm_pix_loss)


def _load_checkpoint_into_model(model, checkpoint_path):
    """
    Load a checkpoint into a model, skipping decoder/mask_token and any keys
    whose tensor shapes do not match the target model.
    """
    model_without_ddp = model.module if hasattr(model, "module") else model

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model", ckpt)

    model_state = model_without_ddp.state_dict()
    filtered = {}
    skipped = []

    for k, v in state_dict.items():
        if k not in model_state:
            skipped.append((k, "missing in model"))
            continue
        if model_state[k].shape != v.shape:
            skipped.append((k, f"shape mismatch ckpt={tuple(v.shape)} model={tuple(model_state[k].shape)}"))
            continue
        filtered[k] = v
    print(f"Loading checkpoint from: {checkpoint_path}")
    print("missing keys in checkpoint that are in model:", [k for k in model_state if k not in state_dict])
    msg = model_without_ddp.load_state_dict(filtered, strict=False)

    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"  loaded keys: {len(filtered)}")
    print(f"  skipped keys: {len(skipped)}")
    if skipped[:5]:
        print("  first skipped keys:")
        for k, reason in skipped[:5]:
            print(f"    - {k}: {reason}")

    if msg.missing_keys:
        print(f"  missing keys after load: {len(msg.missing_keys)}")
    if msg.unexpected_keys:
        print(f"  unexpected keys after load: {len(msg.unexpected_keys)}")

    return msg

def _tensor_to_pil(tensor):
    """Convert a single CHW float tensor to a PIL image (clamp to [0,1])."""
    arr = tensor.clamp(0, 1).permute(1, 2, 0).numpy()
    arr = (arr * 255).astype(np.uint8)
    if arr.shape[2] == 1:
        arr = arr[:, :, 0]
    return PILImage.fromarray(arr)

def _run_model_on_batch(
    model,
    samples,
    mask_ratio,
    device,
    forced_ids_restore=None,
):
    """
    Runs MAE on a batch. If forced_ids_restore is provided, the same masking
    pattern will be reused (correctly) without reconstructing ids_keep.
    """
    model.eval()
    samples = samples.to(device, non_blocking=True)

    with torch.no_grad():
        model_without_ddp = model.module if hasattr(model, "module") else model

        if forced_ids_restore is None:
            # ✅ NORMAL PATH (generate mask)
            latent, mask, ids_restore = model_without_ddp.forward_encoder(
                samples, mask_ratio=mask_ratio
            )
        else:
            x = model_without_ddp.patch_embed(samples)
            x = x + model_without_ddp.pos_embed[:, 1:, :]

            N, L, D = x.shape
            ids_restore = forced_ids_restore.to(device)

            # ---- Step 2: derive ids_keep PROPERLY ----
            len_keep = int(L * (1 - mask_ratio))
            
            # FIX: Recover ids_shuffle from ids_restore
            ids_shuffle = torch.argsort(ids_restore, dim=1)
            ids_keep = ids_shuffle[:, :len_keep]

            # ---- Step 3: gather visible tokens ----
            x = torch.gather(
                x,
                dim=1,
                index=ids_keep.unsqueeze(-1).expand(-1, -1, D),
            )

            # ---- Step 4: add cls token ----
            cls_token = model_without_ddp.cls_token + model_without_ddp.pos_embed[:, :1, :]
            cls_tokens = cls_token.expand(N, -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)

            # ---- Step 5: encoder ----
            for blk in model_without_ddp.blocks:
                x = blk(x)
            x = model_without_ddp.norm(x)

            latent = x

            # ---- Step 6: reconstruct mask from ids_restore (correctly) ----
            mask = torch.ones(N, L, device=device)
            mask[:, :len_keep] = 0
            mask = torch.gather(mask, dim=1, index=ids_restore)

        # ---- Decoder (shared for both paths) ----
        y = model_without_ddp.forward_decoder(latent, ids_restore)

        # ---- Reconstruct images ----
        recon_img = model_without_ddp.unpatchify(y)
        orig_img = samples

        patches = model_without_ddp.patchify(samples)
        mask_broadcast = mask.unsqueeze(-1)

        # Masked input image (for visualization)
        masked_patches = patches * (1 - mask_broadcast)
        masked_img = model_without_ddp.unpatchify(masked_patches)

        # Only show reconstructed parts
        # recon_patches = model_without_ddp.patchify(recon_img)
        # recon_patches = recon_patches * mask_broadcast
        # recon_img = model_without_ddp.unpatchify(recon_patches)

        recon_patches = model_without_ddp.patchify(recon_img)  # (N, L, P*P*C)
        recon_patches = recon_patches * mask_broadcast + patches * (1 - mask_broadcast)
        recon_img = model_without_ddp.unpatchify(recon_patches)

    return orig_img.cpu(), masked_img.cpu(), recon_img.cpu(), ids_restore

def visualize_comparison(
    data_loader,
    device,
    checkpoint1_path,
    checkpoint2_path,
    checkpoint3_path,
    output_pdf,
    args,
    num_images=8,
    checkpoint1_label="Checkpoint 1",
    checkpoint2_label="Checkpoint 2",
    checkpoint3_label="Checkpoint 3",
    checkpoint1_model_name=None,
    checkpoint2_model_name=None,
    checkpoint3_model_name=None,
):
    """
    Loads three checkpoints with potentially different model sizes, runs inference
    on one shared batch, and saves a 5-column PDF grid:
        Original | Masked | Reconstruction 1 | Reconstruction 2 | Reconstruction 3
    """
    ckpt1_model_name = checkpoint1_model_name or args.checkpoint1_model or args.model
    ckpt2_model_name = checkpoint2_model_name or args.checkpoint2_model or args.model
    ckpt3_model_name = checkpoint3_model_name or getattr(args, 'checkpoint3_model', args.model)

    # Build separate models for each checkpoint
    model1 = _build_mae_model(ckpt1_model_name, args).to(device)
    model2 = _build_mae_model(ckpt2_model_name, args).to(device)
    model3 = _build_mae_model(ckpt3_model_name, args).to(device)

    print(f"\n=== Checkpoint 1 ===")
    print(f"  Model: {ckpt1_model_name}")
    print(f"  Input size: {args.input_size}")
    print(f"  Mask ratio: {args.mask_ratio}")

    print(f"\n=== Checkpoint 2 ===")
    print(f"  Model: {ckpt2_model_name}")
    print(f"  Input size: {args.input_size}")
    print(f"  Mask ratio: {args.mask_ratio}")

    print(f"\n=== Checkpoint 3 ===")
    print(f"  Model: {ckpt3_model_name}")
    print(f"  Input size: {args.input_size}")
    print(f"  Mask ratio: {args.mask_ratio}")

    _load_checkpoint_into_model(model1, checkpoint1_path)
    _load_checkpoint_into_model(model2, checkpoint2_path)
    if checkpoint3_path:
        _load_checkpoint_into_model(model3, checkpoint3_path)

    samples = next(iter(data_loader))
    if isinstance(samples, list):
        samples = samples[0]

    if hasattr(args, 'exclude_indices') and args.exclude_indices:
        exclude_indices = [i for i in args.exclude_indices if i < samples.shape[0]]
        if exclude_indices:
            mask = torch.ones(samples.shape[0], dtype=torch.bool)
            mask[exclude_indices] = False
            samples = samples[mask]

    num_images = min(num_images, samples.shape[0])
    samples = samples[:num_images]

    FIXED_SEED = 0

    orig, masked, recon1, shared_ids_restore = _run_model_on_batch(
        model1, samples.clone(), args.mask_ratio, device
    )

    _, _, recon2, _ = _run_model_on_batch(
        model2,
        samples.clone(),
        args.mask_ratio,
        device,
        forced_ids_restore=shared_ids_restore,
    )

    _, _, recon3, _ = _run_model_on_batch(
        model3,
        samples.clone(),
        args.mask_ratio,
        device,
        forced_ids_restore=shared_ids_restore,
    )

    for name, t in [("orig", orig), ("masked", masked), ("recon1", recon1), ("recon2", recon2), ("recon3", recon3)]:
        print(f"  {name}: [{t.min():.3f}, {t.max():.3f}]")

    col_labels = ["Original", "Masked", checkpoint1_label, checkpoint2_label, checkpoint3_label]
    tensors = [orig, masked, recon1, recon2, recon3]

    rows = []
    for i in range(num_images):
        row = [_tensor_to_pil(t[i]) for t in tensors]
        rows.append(row)

    _save_comparison_pdf(
        rows=rows,
        col_labels=col_labels,
        output_path=str(output_pdf),
        img_size=args.input_size,
    )
    print(f"Comparison PDF saved to: {output_pdf}")
 
def _save_comparison_pdf(rows, col_labels, output_path, img_size=224):
    """
    Builds a ReportLab PDF with a header row of column labels and one image
    row per sample.
 
    Layout (landscape A3 for comfortable margins):
        | Original | Masked | Reconstruction 1 | Reconstruction 2 |
        |  img     |  img   |       img        |       img        |
        |  ...     |  ...   |       ...        |       ...        |
    """
    page_width, page_height = landscape(A3)
    margin = 0.4 * inch
 
    doc = SimpleDocTemplate(
        output_path,
        pagesize=landscape(A3),
        leftMargin=margin,
        rightMargin=margin,
        topMargin=margin,
        bottomMargin=margin,
    )
 
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ColHeader",
        parent=styles["Heading2"],
        alignment=TA_CENTER,
        fontSize=11,
        spaceAfter=4,
    )
 
    # # Calculate display size so 4 columns fit across the page
    # usable_width = page_width - 2 * margin
    # cell_width = usable_width / len(col_labels)
    # # Keep aspect ratio square (images are square)
    # cell_img_size = cell_width - 8  # small inner padding
    usable_width = page_width - 2 * margin
    usable_height = page_height - 2 * margin

    n_cols = len(col_labels)
    n_rows_per_page = 8

    cell_width = usable_width / n_cols
    cell_height = usable_height / (n_rows_per_page + 1)  # +1 for header row

    # Use the smaller of width/height to keep square images
    cell_img_size = min(cell_width, cell_height) - 8
    story = []
 
    # Title
    story.append(Paragraph("MAE Reconstruction Comparison", styles["Title"]))
    story.append(Spacer(1, 0.15 * inch))
 
    # Build table data: first row = labels, subsequent rows = images
    table_data = []
 
    # Header row
    header_row = [Paragraph(lbl, title_style) for lbl in col_labels]
    table_data.append(header_row)
 
    # Image rows
    for row_pils in rows:
        img_row = []
        for pil_img in row_pils:
            # Convert PIL → bytes → ReportLab Image
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            buf.seek(0)
            rl_img = RLImage(buf, width=cell_img_size, height=cell_img_size)
            img_row.append(rl_img)
        table_data.append(img_row)
 
    col_widths = [cell_width] * len(col_labels)
    tbl = Table(table_data, colWidths=col_widths)
    tbl.setStyle(TableStyle([
        ("ALIGN",       (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
        ("BACKGROUND",  (0, 0), (-1, 0),  colors.white),
        ("TEXTCOLOR",   (0, 0), (-1, 0),  colors.black),
        ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",    (0, 0), (-1, 0),  18),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0f4f8")]),
        ("GRID",        (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
        ("TOPPADDING",  (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
 
    story.append(tbl)
    doc.build(story)

def load_encoder_only_checkpoint(model_without_ddp, checkpoint_path, args):
    print(f"Loading encoder-only checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    

    state_dict = checkpoint['model']
    print("Checkpoint contains 'model' key.")

    proj_weight_key = 'patch_embed.proj.weight'
    force_reinit_patch_embed = False
    
    if proj_weight_key in state_dict:
        print(f"Found patch_embed projection weights in checkpoint with shape: {state_dict[proj_weight_key].shape}")
        ckpt_in_chans = state_dict[proj_weight_key].shape[1]
        model_in_chans = model_without_ddp.patch_embed.proj.weight.shape[1]
        
        if ckpt_in_chans != model_in_chans:
            print(f"Channel mismatch detected: checkpoint has {ckpt_in_chans} channels, "
                  f"model expects {model_in_chans} channels")
            force_reinit_patch_embed = True
    
    should_reinit_patch_embed = args.reinit_patch_embed or force_reinit_patch_embed
    
    encoder_state_dict = {}
    skipped_patch_embed_keys = []

    for k, v in state_dict.items():
        if k.startswith('decoder') or k == 'mask_token':
            continue

        # Skip patch_embed weights if flag is set OR channel mismatch
        if should_reinit_patch_embed and k.startswith('patch_embed.'):
            skipped_patch_embed_keys.append(k)
            continue
        
        encoder_state_dict[k] = v
    
    msg = model_without_ddp.load_state_dict(encoder_state_dict, strict=False) # ignore decoder
    
    if should_reinit_patch_embed:
        print("Re-initializing patch_embed with Kaiming normal initialization...")
        proj = model_without_ddp.patch_embed.proj
        torch.nn.init.kaiming_normal_(proj.weight, mode='fan_out', nonlinearity='relu')
        if proj.bias is not None:
            torch.nn.init.zeros_(proj.bias)
        print(f"  Patch embed shape: {proj.weight.shape}")
    
    expected_missing = [k for k in msg.missing_keys if k.startswith('decoder') or k == 'mask_token']
    reinit_missing = [k for k in msg.missing_keys if k.startswith('patch_embed.')]
    other_missing = [k for k in msg.missing_keys if k not in expected_missing and k not in reinit_missing]

    print(f"Loaded encoder weights:")
    print(f"  - Missing keys (decoder - expected): {len(expected_missing)}")
    if reinit_missing:
        print(f"  - Missing keys (patch_embed - re-initialized): {len(reinit_missing)}")
    if other_missing:
        print(f"  - Missing keys (OTHER - UNEXPECTED): {other_missing}")
    print(f"  - Unexpected keys: {len(msg.unexpected_keys)}")
    if msg.unexpected_keys:
        print(f"    {msg.unexpected_keys[:5]}..." if len(msg.unexpected_keys) > 5 else f"    {msg.unexpected_keys}")
    
    print("Decoder and mask_token initialized randomly (not loaded from checkpoint)")
    if should_reinit_patch_embed:
        reason = "channel mismatch" if force_reinit_patch_embed else "user flag"
        print(f"Patch_embed re-initialized with Kaiming normal ({reason})")
        
    return msg


def _seed_everything(seed):
    """Seed all random number generators for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Ensure deterministic behavior
    cudnn.deterministic = True
    cudnn.benchmark = False
    
    # Set environment variables for complete reproducibility
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'  # or ':32:8' for larger workspaces
    
    print(f"Seeded everything with seed={seed}")


def main(args):
    run_name = f"MAE-{args.model}-bs{args.batch_size*args.accum_iter*misc.get_world_size()}-ep{args.epochs}-{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    misc.init_distributed_mode(args)

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    # Seed everything for reproducibility
    seed = args.seed + misc.get_rank() + 10
    print(f"Using seed {seed} (base seed {args.seed} + rank {misc.get_rank()})")
    _seed_everything(seed)

    if misc.is_main_process() and not args.no_wandb:
        wandb.init(project="Beyond-DinoV3", entity="nicklechtenborger", config=args, name=run_name) #settings=wandb.Settings(mode='offline')

    transform_train = create_torchvision_compose(use_foreground_crop=True)    
    # simple augmentation
    transform_train = transforms.Compose([
            transforms.RandomResizedCrop(args.input_size, scale=(0.7, 1.0), interpolation=3),  # 3 is bicubic
    #         transforms.RandomHorizontalFlip(),
    #     transforms.Normalize(mean=[0.485], std=[0.229])
    ])
    # #dataset_train = datasets.ImageFolder(os.path.join(args.data_path, 'train'), transform=transform_train)
    args.transform = transform_train


    num_tasks = misc.get_world_size()
    global_rank = misc.get_rank()


    if global_rank == 0 and args.log_dir is not None:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
    else:
        log_writer = None

    print("image_folder", args.train_dataset)
    lmdb_files = [
        p for p in Path(args.train_dataset).rglob("*.lmdb") 
        if "EcoTaxa" not in p.parts
    ]
    print("lmdb_files", lmdb_files)

    dataset = AqQuaDatasetIterableNew(
        lmdb_files=lmdb_files,
        transform=transform_train,
        normalize=True,
        as_tensor=True,
        buffer_size=8192,
        read_multiple=64,
    )
    print("batch_size", args.batch_size)
    

    loader = make_aqqua_dataloader(
        dataset=dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
    )
    
    model = models_mae.__dict__[args.model](norm_pix_loss=args.norm_pix_loss)

    model.to(device)

    model_without_ddp = model
    print("Model = %s" % str(model_without_ddp))

    # if misc.is_main_process() and not args.no_wandb:
    #     wandb.watch(model, log='gradients', log_freq=1000)

    
    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()
    
    if args.lr is None:  # only base_lr is specified
        args.lr = args.blr * eff_batch_size / 256

    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)

    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
        model_without_ddp = model.module
    
    # following timm: set wd as 0 for bias and norm layers
    #param_groups = optim_factory.add_weight_decay(model_without_ddp, args.weight_decay) # does not exist anymore
    decay_params = []
    no_decay_params = []

    for name, param in model_without_ddp.named_parameters():
        if param.requires_grad:
            if 'bias' in name or 'bn' in name or 'ln' in name:  # no weight decay for biases and norm 
                no_decay_params.append(param)
            else:
                decay_params.append(param)

    param_groups = [
        {'params': decay_params, 'weight_decay': args.weight_decay},
        {'params': no_decay_params, 'weight_decay': 0.0}
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    print(optimizer)
    loss_scaler = NativeScaler()


    if args.encoder_checkpoint:
        load_encoder_only_checkpoint(model_without_ddp, args.encoder_checkpoint, args=args)
        print(f"Starting training from epoch {args.start_epoch} with encoder-only initialization")
    elif args.resume:
        misc.load_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer, loss_scaler=loss_scaler)
        print(f"Resumed training from epoch {args.start_epoch}")
    else:
        print("Starting training from scratch (randomly initialized)")

    print("Data loading and model setup complete.")
    if args.visualize_and_exit:
        if args.compare_and_exit:
            if not args.checkpoint1 or not args.checkpoint2:
                raise ValueError("--compare_and_exit requires --checkpoint1 and --checkpoint2")

            visualize_comparison(
                data_loader=loader, 
                device=device,
                checkpoint1_path=args.checkpoint1,
                checkpoint2_path=args.checkpoint2,
                checkpoint3_path=args.checkpoint3,
                output_pdf=args.comparison_pdf,
                args=args,
                num_images=args.num_vis_images,
                checkpoint1_label=args.checkpoint1_label,
                checkpoint2_label=args.checkpoint2_label,
                checkpoint3_label=args.checkpoint3_label,
                checkpoint1_model_name=args.checkpoint1_model,
                checkpoint2_model_name=args.checkpoint2_model,
                checkpoint3_model_name=args.checkpoint3_model,
            )
            return

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):

        train_stats = train_one_epoch(
            model, loader,
            optimizer, device, epoch, loss_scaler,
            log_writer=log_writer,
            labels= False,
            args=args
        )
        if args.output_dir and (epoch % 2 == 0 or epoch + 1 == args.epochs):
            misc.save_model(
                args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                loss_scaler=loss_scaler, epoch=epoch)

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                        'epoch': epoch,}

        if args.output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")
            if not args.no_wandb:
                wandb.log(log_stats)

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == '__main__':
    args = get_args_parser()
    args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)