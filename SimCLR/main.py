import os
from pathlib import Path
import numpy as np
import torch
import torchvision
import argparse
import wandb

# distributed training
import torch.distributed as dist
from torch.nn.parallel import DataParallel
from torch.nn.parallel import DistributedDataParallel as DDP
from aqqua_pytorch_lmdb_dataloader_dev import make_aqqua_dataloader, AqQuaDatasetMap, AqQuaSampler, AqQuaDatasetIterable3

# TensorBoard
from torch.utils.tensorboard import SummaryWriter

# SimCLR
from simclr.simclr import SimCLR
from simclr.modules import NT_Xent, get_resnet, get_grayscale_resnet
from simclr.modules.transformations import TransformsSimCLR
from simclr.modules.sync_batchnorm import convert_model

from model import load_optimizer, save_model
from utils import yaml_config_hook


def train(args, train_loader, model, criterion, optimizer, writer):
    loss_epoch = 0
    is_main_process = dist.get_rank() == 0 if dist.is_initialized() else True

    IMAGES_PER_EPOCH = 10_000_000
    effective_global_batch_size = args.batch_size * args.world_size
    total_global_steps = (IMAGES_PER_EPOCH + effective_global_batch_size - 1) // effective_global_batch_size
    steps_per_local_epoch = (total_global_steps + args.world_size - 1) // args.world_size
    
    if is_main_process:
        print(f"Local steps per epoch (10M images): {steps_per_local_epoch}")
    train_iter = iter(train_loader)

    for step in range(steps_per_local_epoch):
        try:
            x_i, x_j = next(train_iter)
        except StopIteration:
            # Should not happen
            if is_main_process:
                print("Warning: DataLoader ran out of data before steps_per_local_epoch. Resetting iterator.")
            train_iter = iter(train_loader)
            x_i, x_j = next(train_iter)

        optimizer.zero_grad()
        # Use args.device for cuda or local gpu index
        x_i = x_i.to(args.device, non_blocking=True)
        x_j = x_j.to(args.device, non_blocking=True)

        # positive pair, with encoding
        h_i, h_j, z_i, z_j = model(x_i, x_j)

        loss = criterion(z_i, z_j)
        loss.backward()

        optimizer.step()
        # ... (rest of the train function is the same)
        # All-reduce the loss in DDP for correct epoch loss calculation
        if dist.is_available() and dist.is_initialized():
            # NOTE: dist.all_reduce performs an in-place operation and requires the tensor to be on the GPU for NCCL backend
            loss_tensor = loss.data.clone().to(args.device)
            dist.all_reduce(loss_tensor.div_(dist.get_world_size()))
            loss_item = loss_tensor.item()
        else:
            loss_item = loss.item()

        if is_main_process and step % 50 == 0:
            print(f"Step [{step}/{steps_per_local_epoch}]\t Loss: {loss_item}") 

        if is_main_process:
            writer.add_scalar("Loss/train_epoch", loss_item, args.global_step)
            args.global_step += 1

        loss_epoch += loss_item
    
    return loss_epoch / steps_per_local_epoch


def main(args):
    import socket, time, os, sys, re, glob
    def get_last_checkpoint(checkpoint_dir):
        # Assumes filenames like "checkpoint_5.tar"
        files = glob.glob(os.path.join(checkpoint_dir, "checkpoint_*.tar"))
        if not files:
            return None
        latest_file = max(files, key=lambda x: int(re.search(r'checkpoint_(\d+)\.tar', x).group(1)))
        return latest_file

    def print_env(stage):
        rank = os.environ.get("RANK", "None")
        local_rank = os.environ.get("LOCAL_RANK", "None")
        world_size = os.environ.get("WORLD_SIZE", "None")
        slurm_job = os.environ.get("SLURM_JOB_ID", "None")
        print(f"[{stage}] host={socket.gethostname()} SLURM_JOB_ID={slurm_job} RANK={rank} LOCAL_RANK={local_rank} WORLD_SIZE={world_size}", flush=True)

    print_env("before-init")
    time.sleep(0.5)

    args.rank = int(os.environ["RANK"])
    args.world_size = int(os.environ["WORLD_SIZE"])
    args.local_rank = int(os.environ["LOCAL_RANK"])
    
    torch.cuda.set_device(args.local_rank)
    args.device = torch.device("cuda", args.local_rank)
    dist.init_process_group(backend="nccl", init_method="env://")
    args.is_distributed = True
    print_env("after-init")
    
    is_main_process = args.rank == 0
    args.slurm_id = os.environ.get('SLURM_JOB_ID', 'no_slurmid')
    if is_main_process:
        print(f"SLURM Job ID: {args.slurm_id}")
        wandb.init(
        project="Beyond-DinoV3",
        name=f"simclr_{args.slurm_id}",
        dir="/home/nick.lechtenboerger/Beyond-DinoV2/wandb",
        config=vars(args),  # logs all hyperparameters
        )
    
    torch.manual_seed(args.seed + args.rank)
    np.random.seed(args.seed + args.rank)

    # Dataset setup
    lmdb_files = list(Path(args.dataset_dir).rglob("*.lmdb"))
    dataset = AqQuaDatasetIterable3(
        lmdb_files=lmdb_files,
        transform=TransformsSimCLR(size=args.image_size),
        normalize=True,
        buffer_size=8192,
        read_multiple=64,
    )

    train_loader = make_aqqua_dataloader(
        dataset=dataset,
        batch_size=args.batch_size,
        num_workers=12,
        persistent_workers=(12 > 0),
    )

    # Model setup
    encoder = get_resnet(args.resnet, pretrained=False)
    n_features = encoder.fc.in_features
    model = SimCLR(encoder, args.projection_dim, n_features)
    model = model.to(args.device)

    # Optimizer/Loss setup
    # Note: We init optimizer BEFORE loading state so we have correct params to map to
    optimizer, scheduler = load_optimizer(args, model)
    criterion = NT_Xent(args.batch_size, args.temperature, args.world_size) 
    criterion = criterion.to(args.device)


    latest_ckpt_path = get_last_checkpoint(args.checkpoint_dir)
    #latest_ckpt_path = None
    #latest_ckpt_path = "/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/simclr/original/simclr_checkpoint_100.tar"
    if latest_ckpt_path:
        if is_main_process:
            print(f"Found previous checkpoint: {latest_ckpt_path}. Resuming...")
        
        map_location = {'cuda:%d' % 0: 'cuda:%d' % args.local_rank}
        checkpoint = torch.load(latest_ckpt_path, map_location=map_location, weights_only=False)
        
        # Load Model
        # Handle case where checkpoint might be wrapped in 'module.' if saved via DDP
        state_dict = checkpoint.get('state_dict', checkpoint) # Fallback if not dict
        new_state_dict = {}
        for k, v in state_dict.items():
            name = k.replace("module.", "") # remove `module.`
            new_state_dict[name] = v
        model.load_state_dict(new_state_dict)

        # Load Optimizer & Scheduler (if they exist)
        if 'optimizer' in checkpoint and checkpoint['optimizer'] is not None:
            optimizer.load_state_dict(checkpoint['optimizer'])
            if is_main_process: print("Optimizer state loaded.")
        else:
            if is_main_process: print("No optimizer state in checkpoint (fresh start for optimizer).")

        if scheduler and 'scheduler' in checkpoint and checkpoint['scheduler'] is not None:
            scheduler.load_state_dict(checkpoint['scheduler'])

        # Set start epoch
        if 'epoch' in checkpoint:
            args.start_epoch = checkpoint['epoch'] + 1
            if is_main_process: print(f"Resuming from epoch {args.start_epoch}")
    
    elif args.reload and os.path.isfile(args.model_path):
        if is_main_process:
            print(f"No auto-resume checkpoint found. Loading manual: {args.model_path}")
            print("WATNING")
        map_location = {'cuda:%d' % 0: 'cuda:%d' % args.local_rank}
        model.load_state_dict(torch.load(args.model_path, map_location=map_location))
    else:
        print("did not load pretrained weights")

    # DDP Wrapping
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = DDP(model, device_ids=[args.local_rank])

    writer = None
    if is_main_process:
        writer = SummaryWriter()

    args.global_step = 0
    # Attempt to guess global step if resuming (approximate)
    if args.start_epoch > 0:
        steps_per_epoch = len(train_loader) if hasattr(train_loader, '__len__') else 0
        args.global_step = args.start_epoch * steps_per_epoch # Rough estimate for tensorboard

    args.current_epoch = args.start_epoch # Sync current epoch

    # --- Training Loop ---
    for epoch in range(args.start_epoch, args.epochs):
        if args.is_distributed and hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)
        
        lr = optimizer.param_groups[0]["lr"]
        loss_epoch = train(args, train_loader, model, criterion, optimizer, writer)

        if is_main_process and scheduler:
            scheduler.step()

        if args.is_distributed:
            dist.barrier()

        # --- MODIFIED: Save every epoch ---
        if is_main_process:
            # Create a comprehensive checkpoint dictionary
            checkpoint_state = {
                'epoch': epoch,
                'state_dict': model.module.state_dict(), # Unwrap DDP
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict() if scheduler else None,
                'args': args
            }
            
            save_path = os.path.join(args.checkpoint_dir, f"checkpoint_{epoch}.tar")
            torch.save(checkpoint_state, save_path)

            writer.add_scalar("Loss/train", loss_epoch, epoch)
            writer.add_scalar("Misc/learning_rate", lr, epoch)
            print(
                f"Epoch [{epoch}/{args.epochs}]\t Loss: {loss_epoch}\t lr: {round(lr, 5)}"
            )
            wandb.log({
                "train/loss_epoch": loss_epoch,
                "global_step": args.global_step,
            })
            args.current_epoch += 1
        
        if args.is_distributed:
            dist.barrier()

    ## end training
    if is_main_process:
        # Final save logic (similar to inside loop)
        checkpoint_state = {
            'epoch': args.epochs,
            'state_dict': model.module.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict() if scheduler else None,
            'args': args
        }
        save_path = os.path.join(args.model_path, "checkpoint_final.tar")
        torch.save(checkpoint_state, save_path)


if __name__ == "__main__":
    print("Starting SimCLR...")
    parser = argparse.ArgumentParser(description="SimCLR")
    config = yaml_config_hook("/home/nick.lechtenboerger/Beyond-DinoV2/SimCLR/config/config.yaml")
    for k, v in config.items():
        parser.add_argument(f"--{k}", default=v, type=type(v))

    args = parser.parse_args()
    if not os.path.exists(args.model_path):
        os.makedirs(args.model_path)
    
    main(args)