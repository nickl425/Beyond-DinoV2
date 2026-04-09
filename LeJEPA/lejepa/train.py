import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import v2
import timm, wandb, tqdm
from omegaconf import DictConfig
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torchvision.ops import MLP
from aqqua_pytorch_lmdb_dataloader_dev import make_aqqua_dataloader, AqQuaDatasetMap, AqQuaSampler, AqQuaDatasetIterable3
from aqqua_transforms import create_torchvision_compose
from pathlib import Path
import os
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import math
import random
from typing import Optional, Sequence, Tuple, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resized_crop, get_dimensions
from torchvision.transforms import RandomResizedCrop

import warnings


class RandomResizedCropForeground(nn.Module):
    """
    Random resize crop focused on foreground regions detected via various mask methods.
    Selects a random foreground pixel and ensures the crop includes it.
    Attempts to find a crop in one try based on scale and ratio.
    If not possible, falls back to the largest possible crop centered on the
    foreground pixel respecting the chosen aspect ratio.
    Currently only supports Sobel filter for foreground detection.
    Designed for grayscale images.
    """
    def __init__(
        self,
        size: Sequence[int],
        scale: Tuple[float, float] = (0.08, 1.0),
        ratio: Tuple[float, float] = (3.0 / 4.0, 4.0 / 3.0),
        percentile: float = 50.0,
        interpolation: InterpolationMode = InterpolationMode.BILINEAR,
        antialias: Optional[bool] = False,
    ):
        super().__init__()
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        if not isinstance(scale, Sequence) or len(scale) != 2:
             raise ValueError("scale should be a sequence of length 2.")
        if not isinstance(ratio, Sequence) or len(ratio) != 2:
            raise ValueError("ratio should be a sequence of length 2.")
        if scale[0] > scale[1]:
            warnings.warn(f"scale range [{scale[0]}, {scale[1]}] is reversed.")
        if ratio[0] > ratio[1]:
            warnings.warn(f"ratio range [{ratio[0]}, {ratio[1]}] is reversed.")

        self.scale = scale
        self.ratio = ratio
        self.percentile = percentile
        self.interpolation = interpolation
        self.antialias = antialias

    def _sobel_mask(self, img: torch.Tensor) -> torch.Tensor:
        if img.ndim == 2:
            img = img.unsqueeze(0)
        if img.ndim == 3:
            img = img.unsqueeze(0)

        if not torch.is_floating_point(img):
             img = img.float()

        if img.shape[1] > 1: # kinda ugly but works for now
            img = img.mean(dim=1, keepdim=True)
        g_x = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=img.dtype, device=img.device)
        g_y = g_x.t()
        kernels = torch.stack([g_x, g_y]).unsqueeze(1) # 2x1x3x3 (out_channels, in_channels/groups, kH, kW)

        grad = F.conv2d(img, kernels, padding=1)
        mag = torch.sqrt(torch.sum(grad**2, dim=1))

        numel = mag.numel()
        k = int((1 - self.percentile / 100.0) * numel)
        k = max(1, min(k, numel))

        try:
            mag_flat = mag.flatten().float()
            thresh = mag_flat.kthvalue(k).values
        except RuntimeError as e:
            print(f"Warning: kthvalue failed ({e}). Falling back to quantile (potentially less precise).")

            thresh = torch.quantile(mag.float(), (1 - self.percentile / 100.0))

        mask = mag > thresh # (1, H, W)
        mask = mask.squeeze(0)
        return mask


    def _get_mask(self, img: torch.Tensor) -> torch.Tensor:
        input_img = img if img.ndim >=3 else img.unsqueeze(0)

        mask = self._sobel_mask(input_img)

        mask = mask.float().unsqueeze(0).unsqueeze(0) # B C H W = 1 1 H W
        # Dilation equivalent using max_pool
        mask = F.max_pool2d(mask, kernel_size=3, stride=1, padding=1)
        # Erosion equivalent using min_pool (implemented via negative max_pool)
        mask = -F.max_pool2d(-mask, kernel_size=3, stride=1, padding=1)
        mask = mask.squeeze().bool() # H W
        return mask

    @staticmethod
    def get_params_foreground(
        img: torch.Tensor,
        scale: Tuple[float, float],
        ratio: Tuple[float, float],
        foreground_pixels: Tuple[torch.Tensor, torch.Tensor]
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Get parameters for a crop ensuring a foreground pixel is included, in one attempt.
        Tries to meet scale and ratio. If impossible, falls back to largest crop
        centered on the pixel, maintaining the *chosen* aspect ratio.
        Returns None if foreground_pixels is empty.
        """
        C, H, W = get_dimensions(img)
        area = H * W
        ys, xs = foreground_pixels
        num_foreground = len(ys)

        if num_foreground == 0:
            warnings.warn("No foreground pixels found. Falling back to standard random crop.")
            return None

        target_area = area * random.uniform(scale[0], scale[1])
        log_ratio = torch.log(torch.tensor(ratio))
        target_aspect_ratio = math.exp(random.uniform(log_ratio[0].item(), log_ratio[1].item()))

        h_cand = int(round(math.sqrt(target_area / target_aspect_ratio)))
        w_cand = int(round(math.sqrt(target_area * target_aspect_ratio)))

        h_buffer = h_cand // 8
        w_buffer = w_cand // 8

        valid_idx = ((ys > h_buffer) & (ys < H - h_buffer) & (xs > w_buffer) & (xs < W - w_buffer)).nonzero(as_tuple=False).squeeze(1)

        if len(valid_idx) == 0:
            # fallback to all pixels
            rand_idx = random.randrange(num_foreground)
        else:
            rand_idx = valid_idx[random.randrange(len(valid_idx))].item()

        center_y, center_x = ys[rand_idx].item(), xs[rand_idx].item()

        i_min = max(0, center_y - h_cand + 1)
        i_max = min(H - h_cand, center_y)

        j_min = max(0, center_x - w_cand + 1)
        j_max = min(W - w_cand, center_x)

        if i_min <= i_max and j_min <= j_max:
            i = center_y - h_cand // 2
            j = center_x - w_cand // 2
            i = max(0, min(i, H - h_cand))
            j = max(0, min(j, W - w_cand))
            return i, j, h_cand, w_cand

        # --- Fallback Logic ---
        # Executed if:
        # a) w_cand or h_cand were invalid (e.g., 0 or > image dims)
        # b) The valid placement check (i_min <= i_max and j_min <= j_max) failed

        img_ratio = float(W) / float(H)

        if img_ratio < target_aspect_ratio:
            w_fallback = W
            h_fallback = int(round(w_fallback / target_aspect_ratio))
            if h_fallback > H:
                h_fallback = H
                w_fallback = int(round(h_fallback * target_aspect_ratio))
        else:
            h_fallback = H
            w_fallback = int(round(h_fallback * target_aspect_ratio))
            if w_fallback > W:
                w_fallback = W
                h_fallback = int(round(w_fallback / target_aspect_ratio))

        i_fallback = max(0, min(H - h_fallback, center_y - h_fallback // 2))
        j_fallback = max(0, min(W - w_fallback, center_x - w_fallback // 2))

        assert 0 <= i_fallback <= H - h_fallback, f"Fallback i calculation error: i={i_fallback}, H={H}, h={h_fallback}"
        assert 0 <= j_fallback <= W - w_fallback, f"Fallback j calculation error: j={j_fallback}, W={W}, w={w_fallback}"

        return i_fallback, j_fallback, h_fallback, w_fallback


    def forward(self, img: torch.Tensor) -> torch.Tensor:
        mask = self._get_mask(img)
        foreground_pixels = mask.nonzero(as_tuple=True)

        i, j, h, w = self.get_params_foreground(
            img, self.scale, self.ratio, foreground_pixels
        )
        if i is None:
            transform = RandomResizedCrop(
                size=self.size,
                scale=self.scale,
                ratio=self.ratio,
                interpolation=self.interpolation,
                antialias=self.antialias,
            )
            print("Falling back to standard RandomResizedCrop.")
            return transform(img)
        crop = resized_crop(img, i, j, h, w, list(self.size), self.interpolation, antialias=self.antialias)
        return crop


class SIGReg(torch.nn.Module):
    def __init__(self, knots=17):
        super().__init__()
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        A = torch.randn(proj.size(-1), 256, device=proj.device)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


class ViTEncoder(nn.Module):
    def __init__(self, proj_dim=128, img_size=224):
        super().__init__()
        self.backbone = timm.create_model(
            "vit_base_patch16_224",
            pretrained=False,
            num_classes=0,
            drop_path_rate=0.1,
            img_size=img_size,
        )
        self.embed_dim = self.backbone.num_features
        self.proj = MLP(self.embed_dim, [2048, 2048, proj_dim], norm_layer=nn.BatchNorm1d)

    def forward(self, x):
        N, V = x.shape[:2]
        emb = self.backbone(x.flatten(0, 1))
        return emb, self.proj(emb).reshape(N, V, -1).transpose(0, 1)


class MultiViewTransform:
    def __init__(self, transform, n_views=2):
        self.transform = transform
        self.n_views = n_views

    def __call__(self, x):
        # Returns shape (V, C, H, W)
        return torch.stack([self.transform(x) for _ in range(self.n_views)])


def setup_distributed():
    """Initialize distributed training"""
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    return local_rank, dist.get_rank(), dist.get_world_size()


def cleanup_distributed():
    """Clean up distributed training"""
    dist.destroy_process_group()


def load_checkpoint(path, net, opt, scheduler, scaler, sigreg, device):
    """
    Restores all training state from a checkpoint.

    Loads: model weights, projection head, optimizer, scheduler, grad scaler,
    and SIGReg buffers. Returns (start_epoch, global_step) so the training
    loop can continue seamlessly from where it left off.
    
    Backward compatible: handles checkpoints missing scaler_state_dict and sigreg_state_dict.
    """
    ckpt = torch.load(path, map_location=device)

    net.module.load_state_dict(ckpt["model_state_dict"])
    opt.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    
    # Load optional states (backward compatibility with older checkpoints)
    if "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    if "sigreg_state_dict" in ckpt:
        sigreg.load_state_dict(ckpt["sigreg_state_dict"])

    # +1 so we resume from the epoch *after* the one that was saved
    start_epoch = ckpt["epoch"] + 1
    global_step = ckpt.get("global_step", 0)

    return start_epoch, global_step


def main():
    # Setup distributed training
    local_rank, rank, world_size = setup_distributed()
    is_main_process = rank == 0

    cfg = {
        "lamb": 0.02,
        "proj_dim": 384,
        "epochs": 201,
        "images_per_epoch": 250_000,
        "batch_size": 150,
        "n_views": 4,
        "img_size": 224,
        "resume_from": None,
        "checkpoint_path": None,
    }

    if is_main_process:
        wandb.init(project="LeJEPA", config=cfg)

    torch.manual_seed(10 + rank)  # Different seed per process
    lmdb_files = [
        p for p in Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data").rglob("*.lmdb")
        if "EcoTaxa" not in p.parts
    ]
    if is_main_process:
        print(f"Found {len(lmdb_files)} LMDB files")
        print(f"World size: {world_size}, Rank: {rank}, Local rank: {local_rank}")

    base_transform = v2.Compose([
        v2.RandomResizedCrop(cfg["img_size"], scale=(0.08, 1.0)),
        v2.RandomApply([v2.ColorJitter(0.8, 0.8, 0.8, 0.2)], p=0.8),
        v2.RandomGrayscale(p=0.2),
        v2.RandomApply([v2.GaussianBlur(kernel_size=7, sigma=(0.1, 2.0))]),
        v2.RandomHorizontalFlip(),
        v2.ToDtype(torch.float32, scale=True),
    ])

    transform = MultiViewTransform(base_transform, n_views=cfg["n_views"])

    dataset = AqQuaDatasetIterable3(
        lmdb_files=lmdb_files,
        transform=transform,
        normalize=True,
        buffer_size=4096,
        read_multiple=32,
        as_tensor=True,
    )

    train = make_aqqua_dataloader(
        dataset=dataset,
        batch_size=cfg["batch_size"],
        num_workers=10,
    )

    # Calculate steps per epoch based on total images and global batch size
    global_batch_size = cfg["batch_size"] * world_size
    steps_per_epoch = cfg["images_per_epoch"] // global_batch_size

    if is_main_process:
        print(f"Global batch size: {global_batch_size}")
        print(f"Steps per epoch: {steps_per_epoch}")

    # Create model and move to device
    net = ViTEncoder(proj_dim=cfg["proj_dim"], img_size=cfg["img_size"]).to(local_rank)
    net = DDP(net, device_ids=[local_rank])
    sigreg = SIGReg().to(local_rank)

    g1 = {"params": net.parameters(), "lr": 2e-3, "weight_decay": 5e-2}
    opt = torch.optim.AdamW([g1])

    warmup_steps = steps_per_epoch
    total_steps = steps_per_epoch * cfg["epochs"]

    s1 = LinearLR(opt, start_factor=0.01, total_iters=warmup_steps)
    s2 = CosineAnnealingLR(opt, T_max=total_steps - warmup_steps, eta_min=1e-3)
    scheduler = SequentialLR(opt, schedulers=[s1, s2], milestones=[warmup_steps])

    scaler = GradScaler(enabled=True)

    # -------------------------------------------------------------------------
    # Resume from checkpoint if requested
    # -------------------------------------------------------------------------
    start_epoch = 0
    global_step = 0

    if cfg["resume_from"] is not None:
        start_epoch, global_step = load_checkpoint(
            cfg["resume_from"], net, opt, scheduler, scaler, sigreg, local_rank
        )
        if is_main_process:
            print(f"Resumed from '{cfg['resume_from']}' — "
                  f"starting at epoch {start_epoch}, global step {global_step}")

    # -------------------------------------------------------------------------
    # Training loop
    # -------------------------------------------------------------------------
    for epoch in range(start_epoch, cfg["epochs"]):
        net.train()

        if is_main_process:
            pbar = tqdm.tqdm(enumerate(train), total=steps_per_epoch, desc=f"Epoch {epoch+1}")
        else:
            pbar = enumerate(train)

        for step, vs in pbar:
            if step >= steps_per_epoch:
                break

            with autocast("cuda", dtype=torch.bfloat16):
                vs = vs.to(local_rank, non_blocking=True)
                emb, proj = net(vs)
                inv_loss = (proj.mean(0) - proj).square().mean()
                sigreg_loss = sigreg(proj)
                lejepa_loss = sigreg_loss * cfg["lamb"] + inv_loss * (1 - cfg["lamb"])

            opt.zero_grad()
            scaler.scale(lejepa_loss).backward()
            scaler.step(opt)
            scaler.update()
            scheduler.step()

            global_step += 1

            if is_main_process:
                wandb.log({
                    "train/lejepa": lejepa_loss.item(),
                    "train/sigreg": sigreg_loss.item(),
                    "train/inv": inv_loss.item(),
                    "epoch": epoch,
                    "step": global_step,
                })

        if is_main_process and (epoch + 1) % 1 == 0:
            checkpoint = {
                "epoch": epoch,
                "global_step": global_step,
                "model_state_dict": net.module.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "sigreg_state_dict": sigreg.state_dict(),
                "config": cfg,
            }
            save_path = f"{cfg['checkpoint_path']}_img{cfg['img_size']}_epoch{epoch+1}.pt"
            torch.save(checkpoint, save_path)
            if is_main_process:
                print(f"Checkpoint saved to '{save_path}'")

    if is_main_process:
        wandb.finish()

    cleanup_distributed()


if __name__ == "__main__":
    main()