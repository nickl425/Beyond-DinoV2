# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import os

# -- FOR DISTRIBUTED TRAINING ENSURE ONLY 1 DEVICE VISIBLE PER PROCESS
import os
import copy
import logging
import sys
import yaml
from pathlib import Path

import numpy as np

import torch
import torch.distributed as dist

import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_pdf import PdfPages

import wandb

from src.masks.multiblock import MaskCollator as MBMaskCollator
from src.masks.utils import apply_masks
from src.utils.distributed import (
    init_distributed,
    AllReduce
)
from src.utils.logging import (
    CSVLogger,
    gpu_timer,
    grad_logger,
    AverageMeter)
from src.utils.tensors import repeat_interleave_batch
from src.datasets.imagenet1k import make_imagenet1k

from src.helper import (
    load_checkpoint,
    init_model,
    init_opt)
from src.transforms import make_transforms
from aqqua_transforms import create_torchvision_compose


#from aqqua_pytorch_lmdb_dataloader import make_aqqua_dataloader, AqQuaDatasetMap, AqQuaDatasetIterable, AqQuaDatasetIterable2
from aqqua_pytorch_lmdb_dataloader_dev import make_aqqua_dataloader, AqQuaDatasetMap, AqQuaDatasetIterable, AqQuaDatasetIterable3

from pathlib import Path

# --
log_timings = True
log_freq = 10
checkpoint_freq = 1
# --

_GLOBAL_SEED = 0
np.random.seed(_GLOBAL_SEED)
torch.manual_seed(_GLOBAL_SEED)
torch.backends.cudnn.benchmark = True

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


# --------------------------------------------------------------------------- #
#  I-JEPA INPUT VISUALISATION
# --------------------------------------------------------------------------- #

def _to_numpy_image(tensor):
    """CHW float tensor → HWC float in [0, 1], handles colour images."""
    img = tensor.detach().cpu().float()
    # un-normalise with ImageNet stats (best-effort; harmless if already raw)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    if img.shape[0] == 3:
        img = img * std + mean
    img = img.permute(1, 2, 0).numpy()
    img = np.clip(img, 0, 1)
    return img


def _patch_indices_to_grid(mask_indices, n_patches_per_row):
    """Flat patch indices → list of (row, col) tuples."""
    rows = (mask_indices // n_patches_per_row).cpu().numpy()
    cols = (mask_indices %  n_patches_per_row).cpu().numpy()
    return list(zip(rows.tolist(), cols.tolist()))


def _draw_mask_overlay(ax, patch_coords, patch_size, color, alpha, label):
    """Draw coloured semi-transparent rectangles over masked patches."""
    for (r, c) in patch_coords:
        rect = mpatches.Rectangle(
            (c * patch_size, r * patch_size),
            patch_size, patch_size,
            linewidth=0,
            edgecolor="none",
            facecolor=color,
            alpha=alpha,
        )
        ax.add_patch(rect)
    return mpatches.Patch(color=color, alpha=alpha, label=label)


def visualize_input(
    imgs,
    masks_enc,
    masks_pred,
    patch_size=16,
    crop_size=224,
    out_dir="./ijepa_vis",
    max_images=10,
):
    """
    Save one PDF per image showing: original | source (context) | target | combined.

    Call this right after load_imgs() in the training loop, then sys.exit(0).

    Parameters
    ----------
    imgs        : torch.Tensor  (B, C, H, W)
    masks_enc   : list[torch.Tensor]  shape (B, n_keep_enc)  – flat patch indices
    masks_pred  : list[torch.Tensor]  shape (B, n_keep_pred) – flat patch indices
    patch_size  : int
    crop_size   : int
    out_dir     : str   output directory for PDFs
    max_images  : int   how many images from the batch to visualise (default 10)
    """
    os.makedirs(out_dir, exist_ok=True)

    n_patches_per_row = crop_size // patch_size
    n = min(imgs.shape[0], max_images)

    print(f"[visualize_input] Saving {n} visualisations to '{out_dir}' …")

    for img_idx in range(n):
        img_np = _to_numpy_image(imgs[img_idx])

        # collect patch coords across all mask sets
        enc_coords  = list(set(
            c for mset in masks_enc
            for c in _patch_indices_to_grid(mset[img_idx], n_patches_per_row)
        ))
        pred_coords = list(set(
            c for mset in masks_pred
            for c in _patch_indices_to_grid(mset[img_idx], n_patches_per_row)
        ))

        # 3-panel figure: original | source | target
        fig, axes = plt.subplots(1, 3, figsize=(14, 5))
        #fig.suptitle(f"I-JEPA  –  image {img_idx:03d}", fontsize=13, fontweight="bold")

        for ax, title in zip(axes, ["Original", "Context", "Target"]):
            ax.imshow(img_np)
            ax.set_title(title, fontsize=16)
            ax.axis("off")

        lp_src = _draw_mask_overlay(axes[1], enc_coords,  patch_size, "#4fa8f5", 0.55, "Context")

        lp_tgt = _draw_mask_overlay(axes[2], pred_coords, patch_size, "#f5844a", 0.55, "Target")

        # patch grid lines
        for ax in axes[1:]:
            for r in range(n_patches_per_row + 1):
                ax.axhline(r * patch_size - 0.5, color="white", linewidth=0.25, alpha=0.4)
            for c in range(n_patches_per_row + 1):
                ax.axvline(c * patch_size - 0.5, color="white", linewidth=0.25, alpha=0.4)

        axes[2].legend(handles=[lp_src, lp_tgt], loc="upper right", fontsize=14, framealpha=0.7)

        # fig.text(
        #     0.5, 0.01,
        #     (f"Patch size: {patch_size}×{patch_size}  |  "
        #      f"Grid: {n_patches_per_row}×{n_patches_per_row}  |  "
        #      f"Source patches: {len(enc_coords)}  |  "
        #      f"Target patches: {len(pred_coords)}"),
        #     ha="center", fontsize=8, color="#444444",
        # )

        plt.tight_layout(rect=[0, 0.04, 1, 0.96])

        out_path = os.path.join(out_dir, f"ijepa_vis_{img_idx:03d}.pdf")
        with PdfPages(out_path) as pdf:
            pdf.savefig(fig, bbox_inches="tight", dpi=300)
        plt.close(fig)
        print(f"  saved → {out_path}")

    print("[visualize_input] Done.")

# --------------------------------------------------------------------------- #


def infinite_loader(loader):
    """
    Creates an infinite stream from a dataloader. 
    When the loader is exhausted, it is re-initialized.
    """
    iterator = iter(loader)
    while True:
        try:
            yield next(iterator)
        except StopIteration:
            iterator = iter(loader)
            yield next(iterator)

def main(args, resume_preempt=False):

    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #

    # -- META
    use_bfloat16 = args['meta']['use_bfloat16']
    model_name = args['meta']['model_name']
    load_model = args['meta']['load_checkpoint'] or resume_preempt
    r_file = args['meta']['read_checkpoint']
    copy_data = args['meta']['copy_data']
    pred_depth = args['meta']['pred_depth']
    pred_emb_dim = args['meta']['pred_emb_dim']

    # -- DATA
    use_gaussian_blur = args['data']['use_gaussian_blur']
    use_horizontal_flip = args['data']['use_horizontal_flip']
    use_color_distortion = args['data']['use_color_distortion']
    color_jitter = args['data']['color_jitter_strength']
    # --
    batch_size = args['data']['batch_size']
    pin_mem = args['data']['pin_mem']
    num_workers = args['data']['num_workers']
    root_path = args['data']['root_path']
    image_folder = args['data']['image_folder']
    crop_size = args['data']['crop_size']
    crop_scale = args['data']['crop_scale']
    grayscale = args['data']['grayscale']
    
    # [NEW] Check for custom epoch length
    images_per_epoch = args['data'].get('images_per_epoch', None)
    
    # [VIS] Visualisation flag — set to True once to inspect a batch, then set back to False
    visualize_masks = args['meta'].get('visualize_masks', True)
    vis_out_dir     = args['meta'].get('vis_out_dir', './ijepa_vis2')
    # --

    # -- MASK
    allow_overlap = args['mask']['allow_overlap']
    patch_size = args['mask']['patch_size']
    num_enc_masks = args['mask']['num_enc_masks']
    min_keep = args['mask']['min_keep']
    enc_mask_scale = args['mask']['enc_mask_scale']
    num_pred_masks = args['mask']['num_pred_masks']
    pred_mask_scale = args['mask']['pred_mask_scale']
    aspect_ratio = args['mask']['aspect_ratio']
    # --

    # -- OPTIMIZATION
    ema = args['optimization']['ema']
    ipe_scale = args['optimization']['ipe_scale']
    wd = float(args['optimization']['weight_decay'])
    final_wd = float(args['optimization']['final_weight_decay'])
    num_epochs = args['optimization']['epochs']
    warmup = args['optimization']['warmup']
    start_lr = args['optimization']['start_lr']
    lr = args['optimization']['lr']
    final_lr = args['optimization']['final_lr']

    # -- LOGGING
    folder = args['logging']['folder']
    tag = args['logging']['write_tag']

    dump = os.path.join(folder, 'params-ijepa.yaml')
    with open(dump, 'w') as f:
        yaml.dump(args, f)
    # ----------------------------------------------------------------------- #


    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    # set device
    if not torch.cuda.is_available():
        device = torch.device('cpu')
    else:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)

    dist.init_process_group(backend="nccl", init_method="env://")
    print(f"Rank {rank}: Initialized distributed: world_size={world_size}, local_rank={local_rank}")
    logger.info(f'Initialized (rank/world-size) {rank}/{world_size}')
    if rank > 0:
        logger.setLevel(logging.ERROR)

    if rank == 0:
        wandb.init(
            project="Beyond-DinoV3",
            name=tag,
            config={
                "model_name": model_name,
                "batch_size": batch_size,
                "learning_rate": lr,
                "num_epochs": num_epochs,
                "crop_size": crop_size,
                "patch_size": patch_size,
                "num_enc_masks": num_enc_masks,
                "num_pred_masks": num_pred_masks,
                "weight_decay": wd,
                "warmup": warmup,
                "world_size": world_size,
                "use_bfloat16": use_bfloat16,
                "pred_depth": pred_depth,
                "pred_emb_dim": pred_emb_dim,
                "images_per_epoch": images_per_epoch # Log this
            }
        )

    np.random.seed(_GLOBAL_SEED + rank)
    torch.manual_seed(_GLOBAL_SEED + rank)
    
    log_file = os.path.join(folder, f'{tag}_r{rank}.csv')
    save_path = os.path.join(folder, f'{tag}' + '-ep{epoch}.pth.tar')
    latest_path = os.path.join(folder, f'{tag}-latest.pth.tar')
    load_path = None
    if load_model:
        load_path = os.path.join(folder, r_file) if r_file is not None else latest_path

    csv_logger = CSVLogger(log_file,
                           ('%d', 'epoch'),
                           ('%d', 'itr'),
                           ('%.5f', 'loss'),
                           ('%.5f', 'mask-A'),
                           ('%.5f', 'mask-B'),
                           ('%d', 'time (ms)'))

    encoder, predictor = init_model(
        device=device,
        patch_size=patch_size,
        crop_size=crop_size,
        pred_depth=pred_depth,
        pred_emb_dim=pred_emb_dim,
        model_name=model_name,
        grayscale=grayscale)
    target_encoder = copy.deepcopy(encoder)

    mask_collator = MBMaskCollator(
        input_size=crop_size,
        patch_size=patch_size,
        pred_mask_scale=pred_mask_scale,
        enc_mask_scale=enc_mask_scale,
        aspect_ratio=aspect_ratio,
        nenc=num_enc_masks,
        npred=num_pred_masks,
        allow_overlap=allow_overlap,
        min_keep=min_keep)

    transform = create_torchvision_compose(use_foreground_crop=True, grayscale=False)

    print(f": Searching for LMDB files in {image_folder}")
    lmdb_files = [
        p for p in Path(image_folder).rglob("*.lmdb") 
        if "EcoTaxa" not in p.parts
    ]
    print("lmdb_files", lmdb_files)

    dataset = AqQuaDatasetIterable3(
        lmdb_files=lmdb_files,
        transform=transform,
        normalize=True,
        buffer_size=8192,
        read_multiple=32,
    )
    print("batch_size", batch_size)

    unsupervised_loader = make_aqqua_dataloader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=mask_collator,
        persistent_workers=(num_workers > 0),
    )
    
    # ----------------------------------------------------------------------- #
    #  [NEW] IPE CALCULATION & ITERATOR SETUP
    # ----------------------------------------------------------------------- #
    if images_per_epoch is not None:
        # Calculate iterations based on global image count
        # Global Batch Size = batch_size (local) * world_size
        global_batch_size = batch_size * world_size
        ipe = int(images_per_epoch // global_batch_size)
        if rank == 0:
            print(f"Overriding IPE: {images_per_epoch} images -> {ipe} iterations (Global BS: {global_batch_size})")
    else:
        # Fallback to standard length
        ipe = len(unsupervised_loader) 

    print(f'Rank {rank}: ipe = {ipe}')

    # Create the infinite iterator
    train_iterator = infinite_loader(unsupervised_loader)
    # ----------------------------------------------------------------------- #
    
    optimizer, scaler, scheduler, wd_scheduler = init_opt(
        encoder=encoder,
        predictor=predictor,
        wd=wd,
        final_wd=final_wd,
        start_lr=start_lr,
        ref_lr=lr,
        final_lr=final_lr,
        iterations_per_epoch=ipe,
        warmup=warmup,
        num_epochs=num_epochs,
        ipe_scale=ipe_scale,
        use_bfloat16=use_bfloat16)
        
    encoder = DistributedDataParallel(encoder, static_graph=True)
    predictor = DistributedDataParallel(predictor, static_graph=True)
    target_encoder = DistributedDataParallel(target_encoder)
    for p in target_encoder.parameters():
        p.requires_grad = False

    momentum_scheduler = (ema[0] + i*(ema[1]-ema[0])/(ipe*num_epochs*ipe_scale)
                          for i in range(int(ipe*num_epochs*ipe_scale)+1))

    start_epoch = 0
    print('Rank %d: Loading checkpoint' % rank)
    if load_model:
        encoder, predictor, target_encoder, optimizer, scaler, start_epoch = load_checkpoint(
            device=device,
            r_path=load_path,
            encoder=encoder,
            predictor=predictor,
            target_encoder=target_encoder,
            opt=optimizer,
            scaler=scaler)
        for _ in range(start_epoch*ipe):
            scheduler.step()
            wd_scheduler.step()
            next(momentum_scheduler)
            mask_collator.step()
        start_epoch = 0 #TODO param

    def save_checkpoint(epoch):
        save_dict = {
            'encoder': encoder.state_dict(),
            'predictor': predictor.state_dict(),
            'target_encoder': target_encoder.state_dict(),
            'opt': optimizer.state_dict(),
            'scaler': None if scaler is None else scaler.state_dict(),
            'epoch': epoch,
            'loss': loss_meter.avg,
            'batch_size': batch_size,
            'world_size': world_size,
            'lr': lr
        }
        if rank == 0:
            torch.save(save_dict, latest_path)
            if (epoch + 1) % checkpoint_freq == 0:
                torch.save(save_dict, save_path.format(epoch=f'{epoch + 1}'))

    print('Rank %d: Starting training loop' % rank)

    # ----------------------------------------------------------------------- #
    #  MODIFIED TRAINING LOOP
    # ----------------------------------------------------------------------- #
    for epoch in range(start_epoch, num_epochs):
        logger.info('Epoch %d' % (epoch + 1))

        loss_meter = AverageMeter()
        maskA_meter = AverageMeter()
        maskB_meter = AverageMeter()
        time_meter = AverageMeter()

        # [NEW] Loop over range(ipe) instead of loader
        for itr in range(ipe):
            
            # [NEW] Fetch data manually
            udata, masks_enc, masks_pred = next(train_iterator)

            def load_imgs():
                imgs = udata.to(device, non_blocking=True)
                masks_1 = [u.to(device, non_blocking=True) for u in masks_enc]
                masks_2 = [u.to(device, non_blocking=True) for u in masks_pred]
                return (imgs, masks_1, masks_2)
            imgs, masks_enc, masks_pred = load_imgs()

            # [VIS] Visualise source/target mask overlay and exit — runs on rank 0 only.
            #       Set visualize_masks=True in your config (meta.visualize_masks) to trigger.
            #       PDFs are written to vis_out_dir (meta.vis_out_dir, default ./ijepa_vis).
            if rank == 0:
                visualize_input(
                    imgs=imgs,
                    masks_enc=masks_enc,
                    masks_pred=masks_pred,
                    patch_size=patch_size,
                    crop_size=crop_size,
                    out_dir=vis_out_dir,
                    max_images=10,
                )
                print("[visualize_input] Exiting after visualisation (set visualize_masks=False to train).")
                sys.exit(0)

            maskA_meter.update(len(masks_enc[0][0]))
            maskB_meter.update(len(masks_pred[0][0]))

            def train_step():
                _new_lr = scheduler.step()
                _new_wd = wd_scheduler.step()
                
                def forward_target():
                    with torch.no_grad():
                        h = target_encoder(imgs)
                        h = F.layer_norm(h, (h.size(-1),))
                        B = len(h)
                        h = apply_masks(h, masks_pred)
                        h = repeat_interleave_batch(h, B, repeat=len(masks_enc))
                        return h

                def forward_context():
                    z = encoder(imgs, masks_enc)
                    z = predictor(z, masks_enc, masks_pred)
                    return z

                def loss_fn(z, h):
                    loss = F.smooth_l1_loss(z, h)
                    loss = AllReduce.apply(loss)
                    return loss

                with torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bfloat16):
                    h = forward_target()
                    z = forward_context()
                    loss = loss_fn(z, h)

                if use_bfloat16:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                grad_stats = grad_logger(encoder.named_parameters())
                optimizer.zero_grad()

                with torch.no_grad():
                    m = next(momentum_scheduler)
                    for param_q, param_k in zip(encoder.parameters(), target_encoder.parameters()):
                        param_k.data.mul_(m).add_((1.-m) * param_q.detach().data)

                return (loss.detach().item(), _new_lr, _new_wd, grad_stats)
            
            (loss, _new_lr, _new_wd, grad_stats), etime = gpu_timer(train_step)
            loss_meter.update(loss)
            time_meter.update(etime)

            # -- Logging
            def log_stats():
                csv_logger.log(epoch + 1, itr, loss, maskA_meter.val, maskB_meter.val, etime)
                if (itr % log_freq == 0) or np.isnan(loss) or np.isinf(loss):
                    logger.info('[%d, %5d] loss: %.3f '
                                'masks: %.1f %.1f '
                                '[wd: %.2e] [lr: %.2e] '
                                '[mem: %.2e] '
                                '(%.1f ms)'
                                % (epoch + 1, itr,
                                   loss_meter.avg,
                                   maskA_meter.avg,
                                   maskB_meter.avg,
                                   _new_wd,
                                   _new_lr,
                                   torch.cuda.max_memory_allocated() / 1024.**2,
                                   time_meter.avg))

                    if grad_stats is not None:
                        logger.info('[%d, %5d] grad_stats: [%.2e %.2e] (%.2e, %.2e)'
                                    % (epoch + 1, itr,
                                       grad_stats.first_layer,
                                       grad_stats.last_layer,
                                       grad_stats.min,
                                       grad_stats.max))
                
                if rank == 0 and itr % log_freq == 0:
                    wandb_log = {
                        "train/loss": loss_meter.avg,
                        "train/loss_step": loss,
                        "train/mask_A": maskA_meter.avg,
                        "train/mask_B": maskB_meter.avg,
                        "train/learning_rate": _new_lr,
                        "train/weight_decay": _new_wd,
                        "train/time_ms": time_meter.avg,
                        "train/memory_allocated_mb": torch.cuda.max_memory_allocated() / 1024.**2,
                        "epoch": epoch + 1,
                        "iteration": itr,
                    }
                    
                    if grad_stats is not None:
                        wandb_log.update({
                            "train/grad_first_layer": grad_stats.first_layer,
                            "train/grad_last_layer": grad_stats.last_layer,
                            "train/grad_min": grad_stats.min,
                            "train/grad_max": grad_stats.max,
                        })
                    wandb.log(wandb_log)

            log_stats()
            assert not np.isnan(loss), 'loss is nan'

        logger.info('avg. loss %.3f' % loss_meter.avg)
        
        if rank == 0:
            wandb.log({
                "epoch_summary/avg_loss": loss_meter.avg,
                "epoch_summary/avg_time_ms": time_meter.avg,
                "epoch_summary/epoch": epoch + 1,
            })
        
        save_checkpoint(epoch+1)

    if rank == 0:
        wandb.finish()


if __name__ == "__main__":
    main()