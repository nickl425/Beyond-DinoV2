# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path
import argparse
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
import timm
import wandb

from PIL import Image, ImageOps, ImageFilter
from torch import nn, optim
import torch
import torchvision
import torchvision.transforms as transforms
from torchvision.transforms import functional as F

from aqqua_pytorch_lmdb_dataloader_dev import make_aqqua_dataloader, AqQuaDatasetMap, AqQuaDatasetMapDebug, AqQuaSampler, AqQuaDatasetIterable3
from aqqua_transforms import create_torchvision_compose, RandomResizedCropForeground

parser = argparse.ArgumentParser(description='Barlow Twins Training')
parser.add_argument('data', type=Path, metavar='DIR',
                    help='path to dataset')
parser.add_argument('--workers', default=0, type=int, metavar='N',
                    help='number of data loader workers')
parser.add_argument('--epochs', default=1000, type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('--batch-size', default=2048, type=int, metavar='N',
                    help='mini-batch size')
parser.add_argument('--learning-rate-weights', default=0.2, type=float, metavar='LR',
                    help='base learning rate for weights')
parser.add_argument('--learning-rate-biases', default=0.0048, type=float, metavar='LR',
                    help='base learning rate for biases and batch norm parameters')
parser.add_argument('--weight-decay', default=1e-6, type=float, metavar='W',
                    help='weight decay')
parser.add_argument('--lambd', default=0.0051, type=float, metavar='L',
                    help='weight on off-diagonal terms')
parser.add_argument('--projector', default='8192-8192-8192', type=str,
                    metavar='MLP', help='projector MLP')
parser.add_argument('--print-freq', default=100, type=int, metavar='N',
                    help='print frequency')
parser.add_argument('--checkpoint-dir', default='./checkpoint/', type=Path,
                    metavar='DIR', help='path to checkpoint directory')
parser.add_argument('--local_rank', type=int, default=0,
                    help='Local process rank (provided by torchrun)')
parser.add_argument("--grayscale", action="store_true",default=False)
parser.add_argument("--foregroundCrop", action="store_true",)
parser.add_argument('--modernization',action="store_true",
                    help='Use modern optimizer (AdamW) and ViT backbone instead of LARS and ResNet50')
parser.add_argument('--vit-model', type=str, default='vit_base_patch16_224',
                    choices=['vit_small_patch16_224', 'vit_base_patch16_224', 'vit_large_patch16_224'],
                    help='ViT model variant (only used if modernization=true)')
parser.add_argument('--optimizer', type=str, default='adamw',
                    choices=['adamw', 'lion'],
                    help='Modern optimizer choice (only used if modernization=true)')
parser.add_argument('--lr-modern', default=1.5e-4, type=float, metavar='LR',
                    help='base learning rate for modern optimizer (scaled by batch_size/256)')
parser.add_argument('--warmup-epochs', default=10, type=int, metavar='N',
                    help='number of warmup epochs')
parser.add_argument('--images-per-epoch', default=1_000_000, type=int,
                    help='number of images to define one epoch (default: 10M)')
parser.add_argument('--total-images', default=200_000_000, type=int,
                    help='total number of images in dataset (default: 200M)')

def main():
    args = parser.parse_args()
    
    # torchrun automatically sets these env vars
    args.rank = int(os.environ["RANK"])
    args.local_rank = int(os.environ["LOCAL_RANK"])
    args.world_size = int(os.environ["WORLD_SIZE"])
    args.gpu = args.local_rank

    torch.cuda.set_device(args.gpu)
    
    torch.distributed.init_process_group(backend='nccl')
    
    main_worker(args)


def main_worker(args):
    if args.rank == 0:
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        stats_file = open(args.checkpoint_dir / 'stats.txt', 'a', buffering=1)
        print(' '.join(sys.argv))
        print(' '.join(sys.argv), file=stats_file)
        slurm_job_id = os.environ.get('SLURM_JOB_ID')
        wandb.init(
                project="Beyond-DinoV3",
                name=f"barlowtwins_{slurm_job_id}",
                dir="/home/nick.lechtenboerger/Beyond-DinoV2/wandb",
            )


    torch.backends.cudnn.benchmark = True
    
    print(args.gpu, args.rank, args.world_size)
    print(os.environ['CUDA_VISIBLE_DEVICES'])
    print(os.environ.get('RANK'))
    print(os.environ.get('LOCAL_RANK'))
    print(os.environ.get('WORLD_SIZE'))
    print(os.environ.get('SLURM_JOB_ID'))
    
    if args.rank == 0:
        mode = "MODERN" if args.modernization else "LEGACY"
        print(f"\n{'='*50}")
        print(f"Running in {mode} mode")
        if args.modernization:
            print(f"  Backbone: {args.vit_model}")
            print(f"  Optimizer: {args.optimizer.upper()}")
            print(f"  Base LR: {args.lr_modern}")
        else:
            print(f"  Backbone: ResNet50")
            print(f"  Optimizer: LARS")
            print(f"  LR weights: {args.learning_rate_weights}")
            print(f"  LR biases: {args.learning_rate_biases}")
        print(f"  Images per epoch: {args.images_per_epoch:,}")
        print(f"  Total images: {args.total_images:,}")
        print(f"  Logical epochs for full dataset: {args.total_images // args.images_per_epoch}")
        print(f"{'='*50}\n")

    model = BarlowTwins(args).cuda()
    model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    
    if args.modernization:
        # Simplified: always use a single parameter group (no layer-wise decay)
        param_groups = [{'params': model.parameters()}]
        
        if args.optimizer == 'adamw':
            # Scale learning rate with batch size
            scaled_lr = args.lr_modern * (args.batch_size / 256)
            optimizer = optim.AdamW(
                param_groups,
                lr=scaled_lr,
                betas=(0.9, 0.95),
                weight_decay=0.05
            )
    else:
        # Legacy LARS optimizer
        param_weights = []
        param_biases = []
        for param in model.parameters():
            if param.ndim == 1:
                param_biases.append(param)
            else:
                param_weights.append(param)
        parameters = [{'params': param_weights}, {'params': param_biases}]
        model = torch.nn.parallel.DistributedDataParallel(model)
        optimizer = LARS(parameters, lr=0, weight_decay=args.weight_decay,
                        weight_decay_filter=True,
                        lars_adaptation_filter=True)

    if args.modernization:
        model = torch.nn.parallel.DistributedDataParallel(model)

    #automatically resume from checkpoint if it exists; Auskommentiert weil checkpoint optimizer state kann kein grayscale
    if (args.checkpoint_dir / 'checkpoint.pth').is_file():
        print(f"Resuming from checkpoint: {args.checkpoint_dir / 'checkpoint.pth'}")
        ckpt = torch.load(args.checkpoint_dir / 'checkpoint.pth',
                         map_location='cpu')
        #start_epoch = ckpt['epoch']
        model.load_state_dict(ckpt['model'])
        #optimizer.load_state_dict(ckpt['optimizer'])
    else:
        start_epoch = 0
    start_epoch = 0


    lmdb_files = [
        p for p in Path(args.data).rglob("*.lmdb") 
        if "EcoTaxa" not in p.parts
    ]
    print("image_folder", args.data)
    print("lmdb_files", lmdb_files)
    
    # dataset = AqQuaDatasetMap(
    #     lmdb_files=lmdb_files,
    #     transform=Transform(grayscale=args.grayscale, use_foreground_crop=args.foregroundCrop),
    # )
    
    # print("batch_size", args.batch_size)
    # loader = make_aqqua_dataloader(
    #     dataset=dataset,
    #     batch_size=args.batch_size,
    #     num_workers=1,
    #     sampler_type="sequential",
    #     read_multiple=10,
    # )



    dataset = AqQuaDatasetIterable3(
        lmdb_files=lmdb_files,
        transform=Transform(grayscale=args.grayscale, use_foreground_crop=args.foregroundCrop),
        normalize=True,
        buffer_size=8192,
        read_multiple=64,
        #as_pil=True,
    )
    print("batch_size", args.batch_size)
    print("num_workers", args.workers)

    loader = make_aqqua_dataloader(
        dataset=dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
    )

    # Calculate steps per logical epoch
    # Total images per step across all GPUs
    images_per_step = args.batch_size * args.world_size
    steps_per_logical_epoch = args.images_per_epoch // images_per_step
    
    if args.rank == 0:
        print(f"\nSteps per logical epoch: {steps_per_logical_epoch}")
        print(f"Images per step (global): {images_per_step}\n")

    start_time = time.time()
    scaler = torch.amp.GradScaler("cuda")
    
    global_step = 0
    start_epoch = 0
    
    for epoch in range(start_epoch, args.epochs):
        for batch_idx, (y1, y2) in enumerate(loader):
            y1 = y1.cuda(args.gpu, non_blocking=True)
            y2 = y2.cuda(args.gpu, non_blocking=True)
            
            # Calculate logical epoch based on images seen
            logical_epoch = global_step // steps_per_logical_epoch
            step_in_epoch = global_step % steps_per_logical_epoch
            
            if args.modernization:
                adjust_learning_rate_modern(args, optimizer, steps_per_logical_epoch, 
                                           logical_epoch, step_in_epoch)
            else:
                adjust_learning_rate(args, optimizer, steps_per_logical_epoch,
                                   logical_epoch, step_in_epoch)
            #print(y1.shape, y2.shape)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                loss = model.forward(y1, y2)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            if global_step % args.print_freq == 0:
                if args.rank == 0:
                    if args.modernization:
                        stats = dict(epoch=epoch, logical_epoch=logical_epoch,
                                   step=global_step, 
                                   lr=optimizer.param_groups[0]['lr'],
                                   loss=loss.item(),
                                   time=int(time.time() - start_time))
                    else:
                        stats = dict(epoch=epoch, logical_epoch=logical_epoch,
                                   step=global_step,
                                   lr_weights=optimizer.param_groups[0]['lr'],
                                   lr_biases=optimizer.param_groups[1]['lr'],
                                   loss=loss.item(),
                                   time=int(time.time() - start_time))
                    print(json.dumps(stats))
                    print(json.dumps(stats), file=stats_file)

                    wandb.log(stats, step=global_step)
            
            # Save checkpoint at the end of each logical epoch
            if (global_step + 1) % steps_per_logical_epoch == 0:
                if args.rank == 0:
                    state = dict(epoch=epoch + 1, 
                               logical_epoch=logical_epoch + 1,
                               global_step=global_step + 1,
                               model=model.state_dict(),
                               optimizer=optimizer.state_dict())
                    torch.save(state, args.checkpoint_dir / f"{logical_epoch + 1}_checkpoint.pth")
                    print(f"Checkpoint saved at logical epoch {logical_epoch + 1}")
            
            global_step += 1

    if args.rank == 0:
        # save final model
        if args.modernization:
            torch.save(model.module.backbone.state_dict(),
                      args.checkpoint_dir / f'{args.vit_model}.pth')
        else:
            torch.save(model.module.backbone.state_dict(),
                      args.checkpoint_dir / 'resnet50.pth')


# Removed get_layer_wise_param_groups function.


def adjust_learning_rate_modern(args, optimizer, steps_per_epoch, epoch, step_in_epoch):
    """Modern cosine learning rate schedule with warmup."""
    max_epochs = args.epochs
    warmup_epochs = args.warmup_epochs
    
    base_lr = args.lr_modern * (args.batch_size / 256)
    
    # Calculate current step in terms of logical epochs
    current_step = epoch * steps_per_epoch + step_in_epoch
    warmup_steps = warmup_epochs * steps_per_epoch
    max_steps = max_epochs * steps_per_epoch
    
    if current_step < warmup_steps:
        # Linear warmup
        lr = base_lr * current_step / warmup_steps
    else:
        # Cosine decay
        progress = (current_step - warmup_steps) / (max_steps - warmup_steps)
        lr = 0.5 * base_lr * (1 + math.cos(math.pi * progress))
    
    # Simplified: apply learning rate without layer-wise scaling
    for param_group in optimizer.param_groups:
        # Removed 'lr_scale' logic
        param_group['lr'] = lr


def adjust_learning_rate(args, optimizer, steps_per_epoch, epoch, step_in_epoch):
    """Legacy learning rate schedule for LARS."""
    warmup_epochs = 10
    base_lr = args.batch_size / 256
    
    # Calculate current step in terms of logical epochs
    current_step = epoch * steps_per_epoch + step_in_epoch
    warmup_steps = warmup_epochs * steps_per_epoch
    max_steps = args.epochs * steps_per_epoch
    
    if current_step < warmup_steps:
        lr = base_lr * current_step / warmup_steps
    else:
        progress = (current_step - warmup_steps) / (max_steps - warmup_steps)
        q = 0.5 * (1 + math.cos(math.pi * progress))
        end_lr = base_lr * 0.001
        lr = base_lr * q + end_lr * (1 - q)
    
    optimizer.param_groups[0]['lr'] = lr * args.learning_rate_weights
    optimizer.param_groups[1]['lr'] = lr * args.learning_rate_biases


def handle_sigusr1(signum, frame):
    os.system(f'scontrol requeue {os.getenv("SLURM_JOB_ID")}')
    exit()


def handle_sigterm(signum, frame):
    pass


def off_diagonal(x):
    # return a flattened view of the off-diagonal elements of a square matrix
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def get_vit_model(model_name, grayscale=False):
    """Get Vision Transformer model, optionally modified for grayscale."""
    model = timm.create_model(model_name, pretrained=False, num_classes=0)
    
    if grayscale:
        original_patch_embed = model.patch_embed.proj
        model.patch_embed.proj = torch.nn.Conv2d(
            in_channels=1,
            out_channels=original_patch_embed.out_channels,
            kernel_size=original_patch_embed.kernel_size,
            stride=original_patch_embed.stride,
            padding=original_patch_embed.padding,
            bias=False
        )
        print("Modified ViT patch embedding for grayscale input.")
    print("Using ViT model:", model_name, "Grayscale:", grayscale)
    
    return model


class BarlowTwins(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.use_modern = (args.modernization == 'true')
        
        if self.use_modern:
            self.backbone = get_vit_model(args.vit_model, args.grayscale)
            if hasattr(self.backbone, 'num_features'):
                backbone_dim = self.backbone.num_features
                print("num_features")
            elif hasattr(self.backbone, 'embed_dim'):
                backbone_dim = self.backbone.embed_dim
                print("embed_dim")
            else:
                # Default for ViT-B
                print("default 768")
                backbone_dim = 768
        else:
            # Legacy: Use ResNet50 backbone
            if args.grayscale:
                model = torchvision.models.resnet50(zero_init_residual=True)
                original_conv1 = model.conv1
                model.conv1 = torch.nn.Conv2d(
                    in_channels=1,
                    out_channels=original_conv1.out_channels,
                    kernel_size=original_conv1.kernel_size,
                    stride=original_conv1.stride,
                    padding=original_conv1.padding,
                    bias=False
                )
                self.backbone = model
            else:
                self.backbone = torchvision.models.resnet50(zero_init_residual=True)
            self.backbone.fc = nn.Identity()
            backbone_dim = 2048

        # projector
        sizes = [backbone_dim] + list(map(int, args.projector.split('-')))
        layers = []
        for i in range(len(sizes) - 2):
            layers.append(nn.Linear(sizes[i], sizes[i + 1], bias=False))
            layers.append(nn.BatchNorm1d(sizes[i + 1]))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Linear(sizes[-2], sizes[-1], bias=False))
        self.projector = nn.Sequential(*layers)

        # normalization layer for the representations z1 and z2
        self.bn = nn.BatchNorm1d(sizes[-1], affine=False)

    def forward(self, y1, y2):
        z1 = self.projector(self.backbone(y1))
        z2 = self.projector(self.backbone(y2))

        # empirical cross-correlation matrix
        c = self.bn(z1).T @ self.bn(z2)

        # sum the cross-correlation matrix between all gpus
        c.div_(self.args.batch_size)
        torch.distributed.all_reduce(c)

        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
        off_diag = off_diagonal(c).pow_(2).sum()
        loss = on_diag + self.args.lambd * off_diag
        return loss


class LARS(optim.Optimizer):
    def __init__(self, params, lr, weight_decay=0, momentum=0.9, eta=0.001,
                 weight_decay_filter=False, lars_adaptation_filter=False):
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum,
                       eta=eta, weight_decay_filter=weight_decay_filter,
                       lars_adaptation_filter=lars_adaptation_filter)
        super().__init__(params, defaults)

    def exclude_bias_and_norm(self, p):
        return p.ndim == 1

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g['params']:
                dp = p.grad

                if dp is None:
                    continue

                if not g['weight_decay_filter'] or not self.exclude_bias_and_norm(p):
                    dp = dp.add(p, alpha=g['weight_decay'])

                if not g['lars_adaptation_filter'] or not self.exclude_bias_and_norm(p):
                    param_norm = torch.norm(p)
                    update_norm = torch.norm(dp)
                    one = torch.ones_like(param_norm)
                    q = torch.where(param_norm > 0.,
                                  torch.where(update_norm > 0,
                                            (g['eta'] * param_norm / update_norm), one), one)
                    dp = dp.mul(q)

                param_state = self.state[p]
                if 'mu' not in param_state:
                    param_state['mu'] = torch.zeros_like(p)
                mu = param_state['mu']
                mu.mul_(g['momentum']).add_(dp)

                p.add_(mu, alpha=-g['lr'])


class GaussianBlur(object):
    def __init__(self, p):
        self.p = p

    def __call__(self, img, kernel_size=21):
        if random.random() < self.p:
            sigma = random.random() * 1.9 + 0.1
            return F.gaussian_blur(img, kernel_size=kernel_size, sigma=sigma)
        else:
            return img


class Solarization(object):
    def __init__(self, p, threshold=128):
        self.p = p
        self.threshold = threshold / 255.0

    def __call__(self, img):
        if random.random() < self.p:
            return F.solarize(img, threshold=self.threshold)
        else:
            return img


import torchvision.transforms.v2 as T

class Transform:
    def __init__(self, grayscale=False, use_foreground_crop=False):

        if grayscale:
            print("Using grayscale transforms")
            self.transform = create_torchvision_compose(use_foreground_crop=use_foreground_crop)
            self.transform_prime = create_torchvision_compose(use_foreground_crop=use_foreground_crop)

        else:
            self.transform = T.Compose([
                T.ToImage(),                      # ensures input is TVTensor
                T.ToDtype(torch.float32, scale=True),  # replaces ToTensor()

                T.RGB(),

                RandomResizedCropForeground(
                    224,
                ),
                T.RandomHorizontalFlip(p=0.5),

                T.RandomApply([
                    T.ColorJitter(
                        brightness=0.4,
                        contrast=0.4,
                        saturation=0.2,
                        hue=0.1
                    )
                ], p=0.8),

                T.RandomGrayscale(p=0.2),
                GaussianBlur(p=1.0),
                Solarization(p=0.0),
            ])

            self.transform_prime = T.Compose([
                T.ToImage(),
                T.ToDtype(torch.float32, scale=True),

                T.RGB(),

                RandomResizedCropForeground(
                    224,
                ),
                T.RandomHorizontalFlip(p=0.5),

                T.RandomApply([
                    T.ColorJitter(
                        brightness=0.4,
                        contrast=0.4,
                        saturation=0.2,
                        hue=0.1
                    )
                ], p=0.8),

                T.RandomGrayscale(p=0.2),
                GaussianBlur(p=0.1),
                Solarization(p=0.2),
            ])

    def __call__(self, x):
        y1 = self.transform(x)
        y2 = self.transform_prime(x)
        return y1, y2


if __name__ == '__main__':
    main()