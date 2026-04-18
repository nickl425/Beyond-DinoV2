from distributed import is_main_process
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Sampler
from torchvision.transforms import v2
from torchvision.datasets import ImageFolder
import timm
import wandb
import hydra
import tqdm
import os
import time
from omegaconf import DictConfig
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torchvision.ops import MLP
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score

# --- Helper to handle device placement ---
def get_device():
    return torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}")

# --- Infinite Sampler for Fixed Iteration Epochs ---
class InfiniteSampler(Sampler):
    """
    Infinite sampler that shuffles the dataset and yields indices endlessly.
    It automatically handles DDP splitting (distributing indices across ranks).
    """
    def __init__(self, size, rank=0, num_replicas=1, shuffle=True, seed=0):
        self.size = size
        self.rank = rank
        self.num_replicas = num_replicas
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        start_seed = self.seed + self.epoch
        while True:
            # Deterministic shuffling based on epoch and seed
            g = torch.Generator()
            g.manual_seed(start_seed)
            if self.shuffle:
                indices = torch.randperm(self.size, generator=g).tolist()
            else:
                indices = list(range(self.size))

            # Subsample for this specific rank
            indices = indices[self.rank::self.num_replicas]

            yield from indices
            
            # Increment seed for the next pass to ensure different shuffling
            start_seed += 1

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return float('inf')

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
        device = proj.device
        A = torch.randn(proj.size(-1), 256, device=device)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()

class ViTEncoder(nn.Module):
    def __init__(self, proj_dim=128, img_size=128):
        super().__init__()
        self.backbone = timm.create_model(
            "vit_large_patch14_224", #"vit_small_patch8_224", #
            pretrained=False,
            num_classes=512,
            drop_path_rate=0.1,
            img_size=img_size,
        )
        self.proj = MLP(512, [2048, 2048, proj_dim], norm_layer=nn.BatchNorm1d)

    def forward(self, x):
        N, V = x.shape[:2]
        emb = self.backbone(x.flatten(0, 1))
        return emb, self.proj(emb).reshape(N, V, -1).transpose(0, 1)

class AugmentedImageFolder(torch.utils.data.Dataset):
    def __init__(self, root, is_train=True, V=1, img_size=128):
        self.ds = ImageFolder(root)
        self.V = V
        self.is_train = is_train
        
        self.aug = v2.Compose([
            v2.RandomResizedCrop(img_size, scale=(0.08, 1.0)),
            v2.RandomApply([v2.ColorJitter(0.8, 0.8, 0.8, 0.2)], p=0.8),
            v2.RandomGrayscale(p=0.2),
            v2.RandomApply([v2.GaussianBlur(kernel_size=7, sigma=(0.1, 2.0))]),
            v2.RandomApply([v2.RandomSolarize(threshold=128)], p=0.2),
            v2.RandomHorizontalFlip(),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        self.test = v2.Compose([
            v2.Resize(img_size),
            v2.CenterCrop(img_size),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __getitem__(self, i):
        img, label = self.ds[i]
        transform = self.aug if self.is_train else self.test
        views = torch.stack([transform(img) for _ in range(self.V)])
        return views, label

    def __len__(self):
        return len(self.ds)

class MetricsTracker:
    """Track and aggregate metrics across batches"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.metrics = {}
        self.counts = {}
    
    def update(self, **kwargs):
        for key, value in kwargs.items():
            if key not in self.metrics:
                self.metrics[key] = 0.0
                self.counts[key] = 0
            self.metrics[key] += value
            self.counts[key] += 1
    
    def compute(self):
        return {k: v / self.counts[k] for k, v in self.metrics.items()}
    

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


@hydra.main(version_base=None)
def main(cfg: DictConfig):
    # --- DDP INIT ---
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    global_rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if global_rank == 0:
        wandb.init(project="LeJEPA", config=dict(cfg))
    
    torch.manual_seed(0 + global_rank) 
    print("image_size:", cfg.get('image_size', 256))
    image_size = cfg.get('image_size', 256)
    train_ds = AugmentedImageFolder(cfg.train_path, is_train=True, V=cfg.V, img_size=image_size)
    test_ds = AugmentedImageFolder(cfg.val_path, is_train=False, V=1, img_size=image_size)

    IMAGES_PER_EPOCH = 500_000
    
    total_global_batches = IMAGES_PER_EPOCH // cfg.bs
    batches_per_rank = total_global_batches // world_size

    train_sampler = InfiniteSampler(
        size=len(train_ds), 
        rank=global_rank, 
        num_replicas=world_size, 
        shuffle=True
    )
    
    test_sampler = DistributedSampler(test_ds, shuffle=False)

    train_loader = DataLoader(
        train_ds, 
        batch_size=cfg.bs, 
        sampler=train_sampler,
        num_workers=8,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_ds, 
        batch_size=cfg.bs, 
        sampler=test_sampler,
        num_workers=8,
        pin_memory=True
    )

    # --- Models & DDP Wrapping ---
    net = ViTEncoder(proj_dim=cfg.proj_dim, img_size=image_size).to(device)
    probe = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 120)).to(device)
    sigreg = SIGReg().to(device) 

    net = torch.nn.SyncBatchNorm.convert_sync_batchnorm(net)
    net = DDP(net, device_ids=[local_rank])
    probe = DDP(probe, device_ids=[local_rank])

    # Metrics (120 classes for your dataset)
    num_classes = 120
    train_acc = MulticlassAccuracy(num_classes=num_classes, average='micro').to(device)
    test_acc = MulticlassAccuracy(num_classes=num_classes, average='micro').to(device)
    test_f1_micro = MulticlassF1Score(num_classes=num_classes, average='micro').to(device)
    test_f1_macro = MulticlassF1Score(num_classes=num_classes, average='macro').to(device)

    # Optimizer
    g1 = {"params": net.parameters(), "lr": cfg.lr, "weight_decay": 5e-2}
    g2 = {"params": probe.parameters(), "lr": 1e-3, "weight_decay": 1e-7}
    opt = torch.optim.AdamW([g1, g2])
    
    # Scheduler logic based on fixed steps
    warmup_steps = batches_per_rank # Warmup for 1 "epoch"
    total_steps = batches_per_rank * cfg.epochs
    
    s1 = LinearLR(opt, start_factor=0.01, total_iters=warmup_steps)
    s2 = CosineAnnealingLR(opt, T_max=total_steps - warmup_steps, eta_min=1e-3)
    scheduler = SequentialLR(opt, schedulers=[s1, s2], milestones=[warmup_steps])

    scaler = GradScaler(enabled=True)

    start_epoch = 0
    global_step = 0

    if cfg.get("resume_from", None) is not None:
        start_epoch, global_step = load_checkpoint(
            cfg["resume_from"], net, opt, scheduler, scaler, sigreg, device
        )
        if is_main_process:
            print(f"Resumed from '{cfg['resume_from']}' — "
                  f"starting at epoch {start_epoch}, global step {global_step}")
    else:
        if is_main_process:
            print("No checkpoint found, starting from scratch.")

    # Create an iterator from the infinite loader
    train_iterator = iter(train_loader)

    for epoch in range(start_epoch, cfg.epochs):
        # Update sampler epoch for shuffling entropy
        train_sampler.set_epoch(epoch)
        
        net.train(), probe.train()
        train_metrics = MetricsTracker()
        train_acc.reset()
        
        epoch_start = time.time()
        
        # Determine the iterator range for tqdm (only on rank 0)
        pbar = range(batches_per_rank)
        if global_rank == 0:
            pbar = tqdm.tqdm(pbar, desc=f"Epoch {epoch} (500k imgs)", total=batches_per_rank)

        for step in pbar:
            try:
                vs, y = next(train_iterator)
            except StopIteration:
                # Should not happen with InfiniteSampler, but safe to restart
                train_iterator = iter(train_loader)
                vs, y = next(train_iterator)

            with autocast("cuda", dtype=torch.bfloat16):
                vs = vs.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                
                emb, proj = net(vs)
                inv_loss = (proj.mean(0) - proj).square().mean()
                sigreg_loss = sigreg(proj)
                lejepa_loss = sigreg_loss * cfg.lamb + inv_loss * (1 - cfg.lamb)
                
                y_rep, yhat = y.repeat_interleave(cfg.V), probe(emb.detach())
                probe_loss = F.cross_entropy(yhat, y_rep)
                loss = lejepa_loss + probe_loss

            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            scheduler.step()
            
            # Update metrics
            with torch.no_grad():
                preds = yhat.argmax(1)
                train_acc.update(preds, y_rep)
                train_metrics.update(
                    probe_loss=probe_loss.item(),
                    inv_loss=inv_loss.item(),
                    sigreg_loss=sigreg_loss.item(),
                    lejepa_loss=lejepa_loss.item(),
                    total_loss=loss.item()
                )
            
            global_step += 1
            
            # Log every N steps for more frequent updates
            if global_rank == 0 and step % 50 == 0:
                current_metrics = train_metrics.compute()
                wandb.log({
                    "train/probe_loss": current_metrics['probe_loss'],
                    "train/inv_loss": current_metrics['inv_loss'],
                    "train/sigreg_loss": current_metrics['sigreg_loss'],
                    "train/lejepa_loss": current_metrics['lejepa_loss'],
                    "train/total_loss": current_metrics['total_loss'],
                    "train/lr": scheduler.get_last_lr()[0],
                    "train/step": global_step,
                })

        # Compute epoch-level training metrics
        epoch_time = time.time() - epoch_start
        train_acc_value = train_acc.compute()
        
        # Synchronize training accuracy across ranks
        dist.all_reduce(train_acc_value, op=dist.ReduceOp.AVG)
        
        if global_rank == 0:
            final_train_metrics = train_metrics.compute()
            images_per_sec = (batches_per_rank * cfg.bs * world_size) / epoch_time
            
            wandb.log({
                "epoch": epoch,
                "train/epoch_probe_loss": final_train_metrics['probe_loss'],
                "train/epoch_inv_loss": final_train_metrics['inv_loss'],
                "train/epoch_sigreg_loss": final_train_metrics['sigreg_loss'],
                "train/epoch_lejepa_loss": final_train_metrics['lejepa_loss'],
                "train/epoch_total_loss": final_train_metrics['total_loss'],
                "train/epoch_accuracy": train_acc_value.item(),
                "train/images_per_sec": images_per_sec,
                "train/epoch_time": epoch_time,
            })

        # --- Evaluation ---
        net.eval(), probe.eval()
        test_acc.reset()
        test_f1_micro.reset()
        test_f1_macro.reset()
        
        with torch.inference_mode():
            for vs, y in test_loader:
                vs = vs.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with autocast("cuda", dtype=torch.bfloat16):
                    preds = probe(net(vs)[0]).argmax(1)
                    test_acc.update(preds, y)
                    test_f1_micro.update(preds, y)
                    test_f1_macro.update(preds, y)
        
        # Compute metrics (torchmetrics handles DDP synchronization internally)
        test_accuracy = test_acc.compute()
        test_f1_micro_score = test_f1_micro.compute()
        test_f1_macro_score = test_f1_macro.compute()
        
        if global_rank == 0:
            wandb.log({
                "test/accuracy": test_accuracy.item(),
                "test/f1_micro": test_f1_micro_score.item(),
                "test/f1_macro": test_f1_macro_score.item(),
                "test/epoch": epoch,
            })
            print(f"Epoch {epoch} | Test Acc: {test_accuracy:.4f} | F1 Micro: {test_f1_micro_score:.4f} | F1 Macro: {test_f1_macro_score:.4f}")
        if is_main_process and (epoch + 1) % 1 == 0:
            checkpoint = {
                'epoch': epoch,
                'global_step': global_step,
                'model_state_dict': net.module.state_dict(),
                'optimizer_state_dict': opt.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'sigreg_state_dict': sigreg.state_dict(),
            }
            torch.save(checkpoint, f'/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/leJepa/testing/lejepa_{cfg["image_size"]}_{cfg["proj_dim"]}_epoch_{epoch+1}.pt')
    if global_rank == 0:
        wandb.finish()
    
    dist.destroy_process_group()

if __name__ == "__main__":
    main()