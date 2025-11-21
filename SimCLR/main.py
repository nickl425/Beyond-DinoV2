import os
from pathlib import Path
import numpy as np
import torch
import torchvision
import argparse

# distributed training
import torch.distributed as dist
from torch.nn.parallel import DataParallel
from torch.nn.parallel import DistributedDataParallel as DDP
from aqqua_pytorch_lmdb_dataloader import make_aqqua_dataloader, AqQuaDatasetMap, AqQuaSampler, AqQuaDatasetIterable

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
    import socket, time, os, sys
    def print_env(stage):
        rank = os.environ.get("RANK", "None")
        local_rank = os.environ.get("LOCAL_RANK", "None")
        world_size = os.environ.get("WORLD_SIZE", "None")
        slurm_job = os.environ.get("SLURM_JOB_ID", "None")
        print(f"[{stage}] host={socket.gethostname()} SLURM_JOB_ID={slurm_job} RANK={rank} LOCAL_RANK={local_rank} WORLD_SIZE={world_size}", flush=True)

    print_env("before-init")
    # Optionally short sleep to let logs interleave in Slurm/console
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
    if args.rank == 0:
        print(f"SLURM Job ID for checkpoint naming: {args.slurm_id}")
    
    torch.manual_seed(args.seed + args.rank) # Use rank in seed for diversity
    np.random.seed(args.seed + args.rank)

    print("image_folder", args.dataset_dir)

    lmdb_files = list(Path(args.dataset_dir).rglob("*.lmdb"))

    print("lmdb_files", lmdb_files)
    dataset = AqQuaDatasetIterable(
        lmdb_files=lmdb_files,
        transform=TransformsSimCLR(size=args.image_size),
    )
    print("batch_size", args.batch_size)

    train_loader = make_aqqua_dataloader(
        dataset=dataset,
        batch_size=args.batch_size,
        num_workers=12,
        persistent_workers=(12 > 0),
    )
    

    #encoder = get_grayscale_resnet(args.resnet, pretrained=False)
    encoder = get_resnet(args.resnet, pretrained=False)
    n_features = encoder.fc.in_features  # get dimensions of fc layer

    # initialize model
    model = SimCLR(encoder, args.projection_dim, n_features)
    if args.reload:
        # Map location ensures the checkpoint is loaded correctly on the specific device
        model_fp = os.path.join(
            args.model_path, "checkpoint_{}.tar".format(args.epoch_num)
        )
        map_location = {'cuda:%d' % 0: 'cuda:%d' % args.local_rank} if args.is_distributed else args.device
        model.load_state_dict(torch.load(model_fp, map_location=map_location))
        
    model = model.to(args.device)

    # optimizer / loss
    optimizer, scheduler = load_optimizer(args, model)
    criterion = NT_Xent(args.batch_size, args.temperature, args.world_size) 
    criterion = criterion.to(args.device)


    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = DDP(model, device_ids=[args.local_rank])


    writer = None
    if is_main_process:
        writer = SummaryWriter()

    args.global_step = 0
    args.current_epoch = 0
    for epoch in range(args.start_epoch, args.epochs):
        # Set epoch for sampler if a DDP-compatible sampler is used
        if args.is_distributed and hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)
        
        lr = optimizer.param_groups[0]["lr"]
        loss_epoch = train(args, train_loader, model, criterion, optimizer, writer)

        if is_main_process and scheduler:
            scheduler.step()

        if is_main_process and epoch % 10 == 0:
            save_model(args, model, optimizer)

        if is_main_process:
            writer.add_scalar("Loss/train", loss_epoch, epoch)
            writer.add_scalar("Misc/learning_rate", lr, epoch)
            print(
                f"Epoch [{epoch}/{args.epochs}]\t Loss: {loss_epoch / len(train_loader)}\t lr: {round(lr, 5)}"
            )
            args.current_epoch += 1

    ## end training
    if is_main_process:
        save_model(args, model, optimizer)


if __name__ == "__main__":
    print("Starting SimCLR...")
    parser = argparse.ArgumentParser(description="SimCLR")
    config = yaml_config_hook("/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/SimCLR/config/config.yaml")
    for k, v in config.items():
        parser.add_argument(f"--{k}", default=v, type=type(v))

    args = parser.parse_args()
    if not os.path.exists(args.model_path):
        os.makedirs(args.model_path)
    
    main(args)