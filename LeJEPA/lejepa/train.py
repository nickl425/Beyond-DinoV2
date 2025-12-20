import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import v2
import timm, wandb, tqdm
from omegaconf import DictConfig
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torchvision.ops import MLP
from aqqua_pytorch_lmdb_dataloader import make_aqqua_dataloader, AqQuaDatasetMap, AqQuaSampler, AqQuaDatasetIterable
from aqqua_transforms import create_torchvision_compose
from pathlib import Path
import os
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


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
    def __init__(self, proj_dim=128):
        super().__init__()
        self.backbone = timm.create_model(
            "vit_small_patch8_224",
            pretrained=False,
            num_classes=512,
            drop_path_rate=0.1,
            img_size=128,
        )
        self.proj = MLP(512, [2048, 2048, proj_dim], norm_layer=nn.BatchNorm1d)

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


def main():
    # Setup distributed training
    local_rank, rank, world_size = setup_distributed()
    is_main_process = rank == 0
    
    cfg = {
        "lamb": 0.02,
        "proj_dim": 128,
        "epochs": 101,
        "images_per_epoch": 200_000,
        "batch_size": 400,
        "n_views": 4
    }
    
    # Only initialize wandb on main process
    if is_main_process:
        wandb.init(project="LeJEPA", config=cfg)
    
    # Set seed for reproducibility
    torch.manual_seed(0 + rank)  # Different seed per process

    lmdb_files = list(Path("/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data").rglob("*.lmdb"))
    if is_main_process:
        print(f"Found {len(lmdb_files)} LMDB files")
        print(f"World size: {world_size}, Rank: {rank}, Local rank: {local_rank}")

    base_transform = v2.Compose([
        v2.ToTensor(),
        v2.RandomResizedCrop(128, scale=(0.08, 1.0)),
        v2.RandomApply([v2.ColorJitter(0.8, 0.8, 0.8, 0.2)], p=0.8),
        v2.RandomGrayscale(p=0.2),
        v2.RandomApply([v2.GaussianBlur(kernel_size=7, sigma=(0.1, 2.0))]),
        v2.RandomHorizontalFlip(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    transform = MultiViewTransform(base_transform, n_views=cfg["n_views"])
    
    dataset = AqQuaDatasetIterable(
        lmdb_files=lmdb_files,
        transform=transform,
    )

    train = make_aqqua_dataloader(
        dataset=dataset,
        batch_size=cfg["batch_size"],  # Per-GPU batch size
        num_workers=10,
    )

    # Calculate steps per epoch based on total images and global batch size
    global_batch_size = cfg["batch_size"] * world_size
    steps_per_epoch = cfg["images_per_epoch"] // global_batch_size
    
    if is_main_process:
        print(f"Global batch size: {global_batch_size}")
        print(f"Steps per epoch: {steps_per_epoch}")

    # Create model and move to device
    net = ViTEncoder(proj_dim=cfg["proj_dim"]).to(local_rank)
    sigreg = SIGReg().to(local_rank)
    
    # Wrap model with DDP
    net = DDP(net, device_ids=[local_rank])
    
    # Optimizer
    g1 = {"params": net.parameters(), "lr": 2e-3, "weight_decay": 5e-2}
    opt = torch.optim.AdamW([g1])

    # Scheduler
    warmup_steps = steps_per_epoch
    total_steps = steps_per_epoch * cfg["epochs"]
    
    s1 = LinearLR(opt, start_factor=0.01, total_iters=warmup_steps)
    s2 = CosineAnnealingLR(opt, T_max=total_steps - warmup_steps, eta_min=1e-3)
    scheduler = SequentialLR(opt, schedulers=[s1, s2], milestones=[warmup_steps])

    scaler = GradScaler(enabled=True)

    # Training loop
    for epoch in range(cfg["epochs"]):
        net.train()
        
        # Only show progress bar on main process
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
            
            # Only log on main process
            if is_main_process:
                wandb.log({
                    "train/lejepa": lejepa_loss.item(),
                    "train/sigreg": sigreg_loss.item(),
                    "train/inv": inv_loss.item(),
                    "epoch": epoch,
                    "step": epoch * steps_per_epoch + step
                })
        
        # Save checkpoint on main process
        if is_main_process and (epoch + 1) % 50 == 0:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': net.module.state_dict(),  # Use .module to get unwrapped model
                'optimizer_state_dict': opt.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }
            torch.save(checkpoint, f'checkpoint_epoch_{epoch+1}.pt')

    if is_main_process:
        wandb.finish()
    
    cleanup_distributed()


if __name__ == "__main__":
    main()