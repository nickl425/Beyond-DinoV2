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
from aqqua_pytorch_lmdb_dataloader import make_aqqua_dataloader, AqQuaDatasetMap, AqQuaSampler

# TensorBoard
from torch.utils.tensorboard import SummaryWriter

# SimCLR
from simclr import SimCLR
from simclr.modules import NT_Xent, get_resnet, get_grayscale_resnet
from simclr.modules.transformations import TransformsSimCLR
from simclr.modules.sync_batchnorm import convert_model

from model import load_optimizer, save_model
from utils import yaml_config_hook


def train(args, train_loader, model, criterion, optimizer, writer):
    loss_epoch = 0

    # Check if this process is the "main" process for logging/printing
    is_main_process = dist.get_rank() == 0 if dist.is_initialized() else True

    for step, (x_i, x_j) in enumerate(train_loader):
        optimizer.zero_grad()
        # Use args.device for cuda or local gpu index
        x_i = x_i.to(args.device, non_blocking=True)
        x_j = x_j.to(args.device, non_blocking=True)

        # positive pair, with encoding
        h_i, h_j, z_i, z_j = model(x_i, x_j)

        loss = criterion(z_i, z_j)
        loss.backward()

        optimizer.step()

        # All-reduce the loss in DDP for correct epoch loss calculation
        if dist.is_available() and dist.is_initialized():
            # NOTE: dist.all_reduce performs an in-place operation and requires the tensor to be on the GPU for NCCL backend
            loss_tensor = loss.data.clone().to(args.device)
            dist.all_reduce(loss_tensor.div_(dist.get_world_size()))
            loss_item = loss_tensor.item()
        else:
            loss_item = loss.item()

        if is_main_process and step % 50 == 0:
            print(f"Step [{step}/{len(train_loader)}]\t Loss: {loss_item}")

        if is_main_process:
            writer.add_scalar("Loss/train_epoch", loss_item, args.global_step)
            args.global_step += 1

        loss_epoch += loss_item
    return loss_epoch


def main(args):

    args.rank = int(os.environ["RANK"])
    args.world_size = int(os.environ["WORLD_SIZE"])
    args.local_rank = int(os.environ["LOCAL_RANK"])
    
    torch.cuda.set_device(args.local_rank)
    args.device = torch.device("cuda", args.local_rank)
    dist.init_process_group(backend="nccl", init_method="env://")
    args.is_distributed = True

    
    is_main_process = args.rank == 0

    
    torch.manual_seed(args.seed + args.rank) # Use rank in seed for diversity
    np.random.seed(args.seed + args.rank)

    print("image_folder", args.dataset_dir)

    lmdb_files = list(Path(args.dataset_dir).rglob("*.lmdb"))

    print("lmdb_files", lmdb_files)

    dataset = AqQuaDatasetMap(
        lmdb_files=lmdb_files,
        transform=TransformsSimCLR(size=args.image_size),
        read_multiple=1,
    )



    train_loader = make_aqqua_dataloader(
        dataset=dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        sampler_type="sequential",
        sampler_advance=0,
        #sampler=sampler, # Pass sampler if manually created
    )

    # initialize ResNet
    encoder = get_grayscale_resnet(args.resnet, pretrained=False)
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
    # The world_size for NT_Xent is now determined from the environment/initialization
    criterion = NT_Xent(args.batch_size, args.temperature, args.world_size) 
    criterion = criterion.to(args.device) # Move criterion to device

    # DDP / DP
    # DataParallel (DP) is generally discouraged in favor of DDP
    # if args.dataparallel and not args.is_distributed: # Only use DP if not distributed
    #     model = convert_model(model)
    #     model = DataParallel(model)
    # elif args.is_distributed:
        # Use DDP with local rank as the device_ids
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    # Pass device_ids=[args.local_rank] or simply model = DDP(model, device_ids=[args.local_rank])
    # If your model is already on the correct GPU (as done above), DDP(model, device_ids=[local_rank]) is better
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
            writer.add_scalar("Loss/train", loss_epoch / len(train_loader), epoch)
            writer.add_scalar("Misc/learning_rate", lr, epoch)
            print(
                f"Epoch [{epoch}/{args.epochs}]\t Loss: {loss_epoch / len(train_loader)}\t lr: {round(lr, 5)}"
            )
            args.current_epoch += 1

    ## end training
    if is_main_process:
        save_model(args, model, optimizer)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="SimCLR")
    config = yaml_config_hook("/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/SimCLR/config/config.yaml")
    for k, v in config.items():
        parser.add_argument(f"--{k}", default=v, type=type(v))

    args = parser.parse_args()
    if not os.path.exists(args.model_path):
        os.makedirs(args.model_path)
    
    main(args)