import os
import torch
import time
import torch.nn as nn
from pathlib import Path
from typing import Dict, Tuple, Optional, List, Union
from abc import ABC, abstractmethod
import torch.nn.functional as F
import argparse


#from aqqua_pytorch_lmdb_dataloader_dev import make_aqqua_dataloader, AqQuaDatasetMap, AqQuaDatasetIterable
from aqqua_pytorch_lmdb_dataloader import make_aqqua_dataloader, AqQuaDatasetMap, AqQuaDatasetIterable
from aqqua_transforms import create_torchvision_compose
import re
import csv

from omegaconf import OmegaConf
from dinov2.configs import dinov2_default_config

import wandb
import torchvision
from torchvision import transforms
from torchvision.datasets import ImageFolder
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from argparse import Namespace
import dinov2
from dinov2.eval.setup import setup_and_build_model, build_model_for_eval
from SimCLR.simclr.modules.resnet import get_resnet, get_grayscale_resnet
from DinoV3.dinov3.eval.setup import setup_and_build_model as dinov3_setup_and_build_model
from torchmetrics import Accuracy, F1Score, Recall, Precision, MetricCollection
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score, MulticlassRecall, MulticlassPrecision
import MAE.models_vit as models_vit

import h5py
import numpy as np
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from tqdm import tqdm

from wrapper import SSLArchitectureWrapper, SimCLRWrapper, DINOv2Wrapper, DINOv3Wrapper, SimDINOWrapper, MAEWrapper, iJEPAWrapper, BarlowTwinsWrapper, LeJEPAWrapper, SwAVWrapper
from utils import count_class_occurrences, is_main_process, analyze_class_imbalance

pwd = os.getcwd()

def unpack_batch(batch, device, class_names=None):
    """
    Unpacks batch from either AqQua (dict metadata) or ImageFolder (int tensor).
    Returns: (images, labels_list_of_strings)
    """
    images = batch[0].to(device)
    targets = batch[1]

    # Case 1: AqQua (Dictionary with metadata)
    if isinstance(targets, dict):
        labels_str = targets["image-classification"]
        return images, labels_str

    # Case 2: ImageFolder (Tensor of indices)
    elif isinstance(targets, torch.Tensor):
        if class_names is None:
            raise ValueError("class_names must be provided for ImageFolder batches")
        
        # Convert indices to string labels to maintain compatibility with EmbeddingCache
        indices = targets.tolist()
        labels_str = [class_names[i] for i in indices]
        return images, labels_str
    
    else:
        raise TypeError(f"Unknown batch target type: {type(targets)}")


def get_sorted_checkpoints(eval_dir: str) -> list[dict]:
    """
    Scans an eval directory for training_XXXX subdirectories containing
    teacher_checkpoint.pth files, sorted by step count.
    
    Args:
        eval_dir: Path to the eval folder, e.g.
                  '.../simdino/testing/eval/'
    
    Returns:
        List of checkpoint dicts sorted by step count, each with:
          - 'path': full path to teacher_checkpoint.pth
          - 'step': integer step count parsed from folder name
    """
    eval_path = Path(eval_dir)
    pattern = re.compile(r'^(\d+)$')
    
    checkpoints = []
    for entry in eval_path.iterdir():
        match = pattern.match(entry.name)
        if match and entry.is_dir():
            ckpt_file = entry / 'teacher.pt'
            if ckpt_file.exists():
                step = int(match.group(1))
                checkpoints.append({
                    'path': str(ckpt_file),
                    'step': step
                })
    print(checkpoints)
    return sorted(checkpoints, key=lambda x: x['step'])


def append_result_to_csv(csv_path, ckpt_path, dataset_path, metrics):
    """
    Append benchmark result to CSV. Creates file + header if it does not exist.
    """

    file_exists = Path(csv_path).exists()

    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)

        if not file_exists:
            writer.writerow(["name", "dataset_path", "f1_micro", "f1_macro"])

        writer.writerow([
            ckpt_path,
            dataset_path,
            metrics.get("micro", 0),
            metrics.get("macro", 0)
        ])

class EmbeddingCache:
    """Cache for storing and retrieving pre-computed embeddings."""
    
    def __init__(self, cache_dir: str, architecture: str, ckpt_path: str, data_path: str):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.architecture = architecture

        ckpt = Path(ckpt_path)
        ckpt_name = f"{ckpt.parents[2].name}_{ckpt.parent.name}_{ckpt.stem}"  # e.g. "testingbig_999_teacher"
        data_name = Path(data_path).stem
        self.cache_file = self.cache_dir / f"{architecture}_{ckpt_name}_{data_name}_embeddings.h5"

        
    def exists(self) -> bool:
        """Check if cache file exists."""
        return self.cache_file.exists()
    
    def save_embeddings(self, embeddings: torch.Tensor, labels: List[str], 
                       sample_ids: List[str], split: str = "train"):
        """Save embeddings to HDF5 file."""
        mode = 'a' if self.cache_file.exists() else 'w'
        
        with h5py.File(self.cache_file, mode) as f:
            # Create or access split group
            if split in f:
                del f[split]
            
            grp = f.create_group(split)
            
            grp.create_dataset('embeddings', 
                             data=embeddings.cpu().numpy().astype(np.float16),
                             compression='gzip', compression_opts=4)
            
            dt = h5py.special_dtype(vlen=str)
            grp.create_dataset('labels', data=labels, dtype=dt)
            grp.create_dataset('sample_ids', data=sample_ids, dtype=dt)
            
            grp.attrs['num_samples'] = len(labels)
            grp.attrs['embed_dim'] = embeddings.shape[1]
    
    def load_embeddings(self, split: str = "train") -> Tuple[torch.Tensor, List[str], List[str]]:
        """Load embeddings from HDF5 file."""
        with h5py.File(self.cache_file, 'r') as f:
            if split not in f:
                raise KeyError(f"Split '{split}' not found in cache")
            
            grp = f[split]
            embeddings = torch.from_numpy(grp['embeddings'][:]).float()
            labels = [x.decode('utf-8') if isinstance(x, bytes) else x 
                     for x in grp['labels'][:]]
            sample_ids = [x.decode('utf-8') if isinstance(x, bytes) else x 
                         for x in grp['sample_ids'][:]]
            
        return embeddings, labels, sample_ids
    
    def get_info(self) -> Dict:
        """Get information about cached embeddings."""
        if not self.exists():
            return {}
        
        info = {}
        with h5py.File(self.cache_file, 'r') as f:
            for split in f.keys():
                info[split] = {
                    'num_samples': f[split].attrs['num_samples'],
                    'embed_dim': f[split].attrs['embed_dim']
                }
        return info


class EmbeddingDataset(Dataset):
    """Dataset for pre-computed embeddings."""
    
    def __init__(self, embeddings: torch.Tensor, labels: torch.Tensor):
        self.embeddings = embeddings
        self.labels = labels
        
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.embeddings[idx], self.labels[idx]


def compute_and_cache_embeddings(
    pipeline, 
    dataloader, 
    cache: EmbeddingCache,
    split: str = "train",
    force_recompute: bool = False,
    class_names: List[str] = None 
) -> Tuple[torch.Tensor, List[str]]:
    if dist.is_initialized():
        dist.barrier()
    if cache.exists() and not force_recompute:
        try:
            if is_main_process():
                print(f"Loading cached embeddings for {split}...")
            embeddings, labels, sample_ids = cache.load_embeddings(split)
            if is_main_process():
                print(f"Loaded {len(labels)} cached embeddings")
            return embeddings, labels
        except KeyError:
            if is_main_process():
                print(f"Split '{split}' not found in cache, computing embeddings...")
    
    if is_main_process():
        print(f"Computing embeddings for {split} split...")
    
    all_embeddings = []
    all_labels = []
    all_sample_ids = []
    
    pipeline.wrapper.model.eval()
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, disable=not is_main_process())):
            
            # Use helper to handle AqQua vs ImageFolder differences
            images, labels_str = unpack_batch(batch, pipeline.device, class_names)
            
            pipeline.label_mapper.update_counts(labels_str, split)
            
            # Get embeddings
            features = pipeline.wrapper.forward(images)
            
            all_embeddings.append(features.cpu())
            all_labels.extend(labels_str)
            
            # Generate sample IDs
            batch_size_curr = images.shape[0]
            sample_ids = [f"{split}_{batch_idx}_{i}" for i in range(batch_size_curr)]
            all_sample_ids.extend(sample_ids)
            
            if is_main_process() and (batch_idx + 1) % 50 == 0:
                print(f"Processed {batch_idx + 1}/{len(dataloader)} batches")
    
    embeddings_tensor = torch.cat(all_embeddings, dim=0)
    if is_main_process():
        print(f"Saving {len(all_labels)} embeddings to cache...")
        cache.save_embeddings(embeddings_tensor, all_labels, all_sample_ids, split)
        print("Cache saved successfully!")
    if is_main_process():
        print("\n=== Class Distribution ===")
        print(pipeline.label_mapper.get_counts())

    if dist.is_initialized():
        dist.barrier()
    
    return embeddings_tensor, all_labels


def diagnose_bottleneck(pipeline, dataloader, num_batches=10):
    """Diagnose where the bottleneck is in your pipeline."""
    
    pipeline.wrapper.model.eval()
    
    times = {
        'data_loading': [],
        'to_device': [],
        'forward_pass': [],
        'total': []
    }
    
    print("Starting bottleneck diagnosis...")
    print(f"Batch size: {dataloader.batch_size}")
    print(f"Num workers: {dataloader.num_workers}")
    
    start_total = time.time()
    
    for batch_idx, batch in enumerate(dataloader):
        if batch_idx >= num_batches:
            break
            
        iter_start = time.time()        
        data_load_time = time.time() - iter_start
        
        device_start = time.time()
        images = batch[0].to(pipeline.device)
        device_time = time.time() - device_start
        
        forward_start = time.time()
        with torch.no_grad():
            features = pipeline.wrapper.forward(images)
        torch.cuda.synchronize()
        forward_time = time.time() - forward_start
        
        total_time = time.time() - iter_start
        
        times['data_loading'].append(data_load_time)
        times['to_device'].append(device_time)
        times['forward_pass'].append(forward_time)
        times['total'].append(total_time)
        
        print(f"\nBatch {batch_idx + 1}:")
        print(f"  Data loading: {data_load_time:.3f}s")
        print(f"  To device:    {device_time:.3f}s")
        print(f"  Forward pass: {forward_time:.3f}s")
        print(f"  Total:        {total_time:.3f}s")
    
    print("\n" + "="*50)
    print("AVERAGE TIMES (excluding first batch warmup):")
    print("="*50)
    for key in times:
        avg_time = sum(times[key][1:]) / len(times[key][1:]) if len(times[key]) > 1 else times[key][0]
        print(f"{key:20s}: {avg_time:.3f}s")
    
    total_elapsed = time.time() - start_total
    print(f"\nTotal time for {num_batches} batches: {total_elapsed:.2f}s")
    print(f"Throughput: {dataloader.batch_size * num_batches / total_elapsed:.1f} images/sec")
    
    avg_times = {k: sum(v[1:]) / len(v[1:]) if len(v) > 1 else v[0] for k, v in times.items()}
    bottleneck = max(avg_times.items(), key=lambda x: x[1])
    print(f"\n BOTTLENECK: {bottleneck[0]} ({bottleneck[1]:.3f}s)")
    
    return times


def train_linear_probe_from_embeddings(
    pipeline,
    train_embeddings: torch.Tensor,
    train_labels: torch.Tensor,
    val_embeddings: torch.Tensor,
    val_labels: torch.Tensor,
    epochs: int = 10,
    lr: float = 0.001,
    batch_size: int = 256
):
    """
    Train linear probe using pre-computed embeddings.
    """

    train_dataset = EmbeddingDataset(train_embeddings, train_labels)
    val_dataset = EmbeddingDataset(val_embeddings, val_labels)
    
    if dist.is_initialized():
        from torch.utils.data.distributed import DistributedSampler
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        val_sampler = DistributedSampler(val_dataset, shuffle=False)
        shuffle = False
    else:
        train_sampler = None
        val_sampler = None
        shuffle = True
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=shuffle if train_sampler is None else False,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        sampler=val_sampler,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    optimizer = torch.optim.Adam(pipeline.linear_probe.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    val_f1_macro = 0.0
    val_f1_micro = 0.0
    
    if is_main_process():
        print("Starting linear probe training with cached embeddings...")
    
    for epoch in range(epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        
        pipeline.linear_probe.train()
        pipeline.train_metrics.reset()
        train_loss = 0.0
        num_batches = 0
        
        for batch_idx, (embeddings, labels) in enumerate(train_loader):
            embeddings = embeddings.to(pipeline.device)
            labels = labels.to(pipeline.device)
            
            # Forward pass (no SSL model needed!)
            outputs = pipeline.linear_probe(embeddings)
            loss = criterion(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            num_batches += 1
            
            # Update metrics
            pipeline.train_metrics.update(outputs, labels)
            
            if is_main_process() and (batch_idx + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs} - Batch {batch_idx+1}/{len(train_loader)} - "
                      f"Loss: {loss.item():.4f}")
        
        if dist.is_initialized():
            train_loss_tensor = torch.tensor([train_loss], device=pipeline.device)
            num_batches_tensor = torch.tensor([num_batches], device=pipeline.device)
            dist.all_reduce(train_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(num_batches_tensor, op=dist.ReduceOp.SUM)
            train_loss = train_loss_tensor.item()
            num_batches = num_batches_tensor.item()
        
        train_metrics_dict = pipeline.train_metrics.compute()
        epoch_train_loss = train_loss / num_batches
        
        val_metrics_dict = evaluate_from_embeddings(pipeline, val_loader)
        
        if val_metrics_dict['f1_macro'] > val_f1_macro:
            val_f1_macro = val_metrics_dict['f1_macro'].item()

        if val_metrics_dict['f1_micro'] > val_f1_micro:
            val_f1_micro = val_metrics_dict['f1_micro'].item()
        
        if is_main_process():
            wandb_log = {
                "epoch": epoch + 1,
                "train_loss": epoch_train_loss,
                "train_accuracy": train_metrics_dict['accuracy'].item(),
                "train_f1_micro": train_metrics_dict['f1_micro'].item(),
                "train_f1_macro": train_metrics_dict['f1_macro'].item(),
                "val_accuracy": val_metrics_dict['accuracy'].item(),
                "val_f1_micro": val_metrics_dict['f1_micro'].item(),
                "val_f1_macro": val_metrics_dict['f1_macro'].item(),
            }
            wandb.log(wandb_log)
            
            print(f"\nEpoch {epoch+1}/{epochs} Summary:")
            print("Train metrics:")
            for key, value in train_metrics_dict.items():
                print(f"  {key}: {value.item():.4f}")
            print("Validation metrics:")
            for key, value in val_metrics_dict.items():
                print(f"  {key}: {value.item():.4f}")

    return val_f1_macro , val_f1_micro


def evaluate_from_embeddings(pipeline, dataloader) -> Dict[str, torch.Tensor]:
    """Evaluate using pre-computed embeddings."""
    pipeline.linear_probe.eval()
    pipeline.val_metrics.reset()
    
    with torch.no_grad():
        for embeddings, labels in dataloader:
            embeddings = embeddings.to(pipeline.device)
            labels = labels.to(pipeline.device)
            
            outputs = pipeline.linear_probe(embeddings)
            pipeline.val_metrics.update(outputs, labels)
    
    return pipeline.val_metrics.compute()


def is_main_process():
    """Check if this is the main process."""
    return not dist.is_initialized() or dist.get_rank() == 0


class LabelMapper:
    """Creates and maintains consistent label-to-index mapping."""
    
    def __init__(self):
        self.label_to_idx: Dict[str, int] = {}
        self.idx_to_label: Dict[int, str] = {}
        self._is_fitted = False

        self.counts = {
            "train": {},
            "val": {},
            "all": {},
        }
    
    def fit(self, labels: List[str]):
        """Create mapping from unique labels."""
        unique_labels = sorted(set(labels))
        self.label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}
        self._is_fitted = True
        if is_main_process():
            print(f"Label mapping created with {len(self.label_to_idx)} classes:")
            for label, idx in self.label_to_idx.items():
                print(f"  {idx}: {label}")
        return self
    
    def transform(self, labels: List[str]) -> torch.Tensor:
        """Convert string labels to indices."""
        if not self._is_fitted:
            raise RuntimeError("LabelMapper must be fitted before transform")
        return torch.tensor([self.label_to_idx[label] for label in labels])
    
    def fit_transform(self, labels: List[str]) -> torch.Tensor:
        """Fit and transform in one step."""
        self.fit(labels)
        return self.transform(labels)
    
    def update_counts(self, labels: List[str], split: str):
        """
        Update per-split and overall class counts.
        split must be one of: 'train', 'val', 'test'
        """
        if split not in self.counts:
            raise ValueError(f"Invalid split '{split}'. Must be train/val/test.")

        for lbl in labels:
            # Update per-split
            self.counts[split][lbl] = self.counts[split].get(lbl, 0) + 1
            # Update global
            self.counts["all"][lbl] = self.counts["all"].get(lbl, 0) + 1

    def get_counts(self) -> Dict[str, Dict[str, int]]:
        """Return nested dictionary with class counts per split."""
        return self.counts
    
    @property
    def num_classes(self) -> int:
        return len(self.label_to_idx)


class LinearProbe(nn.Module):
    """Linear probe for downstream task evaluation."""
    
    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.linear = nn.Linear(in_features, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class SSLBenchmarkPipeline:
    """Main pipeline for benchmarking SSL architectures."""

    ARCHITECTURE_MAP = {
        'simclr': SimCLRWrapper,
        'dinov2': DINOv2Wrapper,
        'dinov3': DINOv3Wrapper,
        'simdino': SimDINOWrapper,
        'mae': MAEWrapper,
        'ijepa': iJEPAWrapper,
        'barlowtwins': BarlowTwinsWrapper,
        'lejepa': LeJEPAWrapper,
        'swav': SwAVWrapper,
    }

    def __init__(self, checkpoint_path: str, architecture: str, local_rank: int, color_format: str = "rgb", **kwargs):
        self.architecture = architecture.lower()
        self.device = f"cuda:{local_rank}"
        self.local_rank = local_rank
        self.ckpt_path = checkpoint_path
        self.color_format = color_format.lower()
        self.class_names = None
        self.kwargs = kwargs
        print("kwargs:", self.kwargs)
        if kwargs.get("img_size") is not None:
            self.img_size = kwargs["img_size"]
            print(f"Using custom image size: {self.img_size}")
        else:
            self.img_size = 224
        
        if self.architecture not in self.ARCHITECTURE_MAP:
            raise ValueError(f"Unknown architecture: {architecture}. Supported: {list(self.ARCHITECTURE_MAP.keys())}")
        
        wrapper_class = self.ARCHITECTURE_MAP[self.architecture]
        self.wrapper = wrapper_class(checkpoint_path, self.device, **self.kwargs)
        if dist.is_initialized():
            dist.barrier()
        self.wrapper.load_model()
        if dist.is_initialized():
            dist.barrier()


        num_channels = 3 if self.color_format == "rgb" else 1
        grayscale = True if self.color_format not in ["rgb", "rgba"] else False
        self.transform = create_torchvision_compose(
            use_foreground_crop=False,
            grayscale=grayscale,
            size=self.img_size
        )

        if is_main_process():
            print(f"Transform configured with num_channels={num_channels} for format '{self.color_format}'")

        self.linear_probe = None
        self.train_metrics = None
        self.val_metrics = None

    @classmethod
    def needs_distributed(cls, architecture: str) -> bool:
        """Check if an architecture needs distributed to be initialized."""
        architecture = architecture.lower()
        if architecture not in cls.ARCHITECTURE_MAP:
            raise ValueError(f"Unknown architecture: {architecture}")
        wrapper_class = cls.ARCHITECTURE_MAP[architecture]
        # Create temporary instance to check
        temp_wrapper = wrapper_class("", "cuda:0")
        return temp_wrapper.needs_distributed_init()
    
    def create_label_mapping(self, dataset) -> LabelMapper:
        """Create label mapping from dataset (only on rank 0)."""
        
        if is_main_process():
            # Check if dataset has explicit classes (ImageFolder)
            if hasattr(dataset, "classes"):
                print(f"Detected dataset with {len(dataset.classes)} explicit classes. Using them.")
                all_labels = dataset.classes
                # Store for later retrieval in batch loop
                self.class_names = all_labels 
            else:
                # Fallback to scanning (AqQua)
                print("Creating label mapping from all data (scanning)...")
                all_labels = set()
                
                print(f"Scanning all {len(dataset)} samples for unique labels...")
                
                temp_loader = make_aqqua_dataloader(
                    dataset=dataset,
                    batch_size=512,
                    num_workers=8,
                    sampler_type="random",
                )
                
                for batch_idx, batch in enumerate(temp_loader):
                    labels = batch[1]["image-classification"]
                    if isinstance(labels, list):
                        all_labels.update(labels)
                    else:
                        all_labels.update(labels.tolist() if hasattr(labels, 'tolist') else labels)
                    if (batch_idx + 1) % 100 == 0:
                        print(f"  Processed batch {batch_idx + 1}/{len(temp_loader)}, found {len(all_labels)} unique labels so far...")
                
                all_labels = list(all_labels)
            
            print(f"Found {len(all_labels)} total labels, {len(set(all_labels))} unique")
            self.label_mapper = LabelMapper().fit(all_labels)
            num_classes = self.label_mapper.num_classes
        else:
            num_classes = None
        
        if dist.is_initialized():
            if is_main_process():
                num_classes_tensor = torch.tensor([num_classes], dtype=torch.long, device=self.device)
            else:
                num_classes_tensor = torch.tensor([0], dtype=torch.long, device=self.device)
            
            dist.broadcast(num_classes_tensor, src=0)
            num_classes = num_classes_tensor.item()
            
            if is_main_process():
                label_to_idx = self.label_mapper.label_to_idx
            else:
                label_to_idx = None
            
            label_to_idx_list = [label_to_idx]
            dist.broadcast_object_list(label_to_idx_list, src=0)
            
            if not is_main_process():
                self.label_mapper = LabelMapper()
                self.label_mapper.label_to_idx = label_to_idx_list[0]
                self.label_mapper.idx_to_label = {idx: label for label, idx in self.label_mapper.label_to_idx.items()}
                self.label_mapper._is_fitted = True
                
                # Sync class names list for ImageFolder workers
                if hasattr(dataset, "classes"):
                    self.class_names = dataset.classes
                # Use the mapper's list if dataset classes not available directly on worker
                if self.class_names is None and label_to_idx_list[0] is not None:
                    # Reconstruct list from keys sorted by values
                    sorted_items = sorted(label_to_idx_list[0].items(), key=lambda item: item[1])
                    self.class_names = [k for k, v in sorted_items]

        
        embed_dim = self.wrapper.get_embedding_dim()
        self.linear_probe = LinearProbe(embed_dim, num_classes).to(self.device)
        
        if dist.is_initialized():
            self.linear_probe = DDP(self.linear_probe, device_ids=[self.local_rank])
        
        self._initialize_metrics(num_classes)
        
        if is_main_process():
            print(f"Linear probe initialized with {embed_dim} input features and {num_classes} output classes")
        
        return self.label_mapper
    
    def _initialize_metrics(self, num_classes: int):

        self.train_metrics = MetricCollection({
            'accuracy': MulticlassAccuracy(num_classes=num_classes, average='micro'),
            'f1_micro': MulticlassF1Score(num_classes=num_classes, average='micro'),
            'f1_macro': MulticlassF1Score(num_classes=num_classes, average='macro'),
            'recall_micro': MulticlassRecall(num_classes=num_classes, average='micro'),
            'recall_macro': MulticlassRecall(num_classes=num_classes, average='macro'),
            'precision_micro': MulticlassPrecision(num_classes=num_classes, average='micro'),
            'precision_macro': MulticlassPrecision(num_classes=num_classes, average='macro'),
        }).to(self.device)
        
        self.val_metrics = MetricCollection({
            'accuracy': MulticlassAccuracy(num_classes=num_classes, average='micro'),
            'f1_micro': MulticlassF1Score(num_classes=num_classes, average='micro'),
            'f1_macro': MulticlassF1Score(num_classes=num_classes, average='macro'),
            'recall_micro': MulticlassRecall(num_classes=num_classes, average='micro'),
            'recall_macro': MulticlassRecall(num_classes=num_classes, average='macro'),
            'precision_micro': MulticlassPrecision(num_classes=num_classes, average='micro'),
            'precision_macro': MulticlassPrecision(num_classes=num_classes, average='macro'),
        }).to(self.device)
        
    def train_linear_probe(self, train_loader, val_loader, epochs: int = 10, lr: float = 0.001):
        optimizer = torch.optim.Adam(self.linear_probe.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        
        val_f1_macro = 0.0
        val_f1_micro = 0.0
        world_size = dist.get_world_size() if dist.is_initialized() else 1

        if is_main_process():
            print("Starting linear probe training...")
        
        for epoch in range(epochs):
            self.linear_probe.train()
            self.train_metrics.reset()
            
            train_loss = 0.0
            num_batches = 0
                        
            for batch_idx, batch in enumerate(train_loader):
                
                images, labels_str = unpack_batch(batch, self.device, self.class_names)
                labels = self.label_mapper.transform(labels_str).to(self.device)
                
                with torch.no_grad():
                    features = self.wrapper.forward(images)
                
                outputs = self.linear_probe(features)
                loss = criterion(outputs, labels)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                num_batches += 1
                
                self.train_metrics.update(outputs, labels)
                
                if is_main_process() and (batch_idx + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs} - Batch {batch_idx+1}/{len(train_loader)} - "
                          f"Loss: {loss.item():.4f}")
            
            # Aggregate loss across all ranks
            if dist.is_initialized():
                train_loss_tensor = torch.tensor([train_loss], device=self.device)
                num_batches_tensor = torch.tensor([num_batches], device=self.device)
                
                dist.all_reduce(train_loss_tensor, op=dist.ReduceOp.SUM)
                dist.all_reduce(num_batches_tensor, op=dist.ReduceOp.SUM)
                
                train_loss = train_loss_tensor.item()
                num_batches = num_batches_tensor.item()
            
            train_metrics_dict = self.train_metrics.compute()
            epoch_train_loss = train_loss / num_batches
            
            val_metrics_dict = self.evaluate(val_loader)
            
            if val_metrics_dict['accuracy'] > val_f1_macro:
                val_f1_macro = val_metrics_dict['accuracy'].item()
            
            if val_metrics_dict['f1_micro'] > val_f1_micro:
                val_f1_micro = val_metrics_dict['f1_micro'].item()
            
            if is_main_process():
                wandb_log = {
                    "epoch": epoch + 1,
                    "train_loss": epoch_train_loss,
                    "train_accuracy": train_metrics_dict['accuracy'].item(),
                    "train_f1_micro": train_metrics_dict['f1_micro'].item(),
                    "train_f1_macro": train_metrics_dict['f1_macro'].item(),
                    "train_recall_micro": train_metrics_dict['recall_micro'].item(),
                    "train_recall_macro": train_metrics_dict['recall_macro'].item(),
                    "train_precision_micro": train_metrics_dict['precision_micro'].item(),
                    "train_precision_macro": train_metrics_dict['precision_macro'].item(),
                    "val_accuracy": val_metrics_dict['accuracy'].item(),
                    "val_f1_micro": val_metrics_dict['f1_micro'].item(),
                    "val_f1_macro": val_metrics_dict['f1_macro'].item(),
                    "val_recall_micro": val_metrics_dict['recall_micro'].item(),
                    "val_recall_macro": val_metrics_dict['recall_macro'].item(),
                    "val_precision_micro": val_metrics_dict['precision_micro'].item(),
                    "val_precision_macro": val_metrics_dict['precision_macro'].item(),
                }
                wandb.log(wandb_log)
                
                print(f"\nEpoch {epoch+1}/{epochs} Summary:")
                print(f"  Train Loss: {epoch_train_loss:.4f}")
                print(f"  Train Acc: {train_metrics_dict['accuracy'].item()*100:.2f}%")
                print(f"  Train F1 (micro/macro): {train_metrics_dict['f1_micro'].item():.4f} / {train_metrics_dict['f1_macro'].item():.4f}")
                print(f"  Val Acc: {val_metrics_dict['accuracy'].item()*100:.2f}%")
                print(f"  Val F1 (micro/macro): {val_metrics_dict['f1_micro'].item():.4f} / {val_metrics_dict['f1_macro'].item():.4f}")
        
        return {"macro": val_f1_macro * 100, "micro": val_f1_micro * 100}
    
    def evaluate(self, dataloader) -> Dict[str, torch.Tensor]:
        """Evaluate the model and return all metrics."""
        self.linear_probe.eval()
        self.val_metrics.reset()
        
        with torch.no_grad():
            for batch in dataloader:
                images, labels_str = unpack_batch(batch, self.device, self.class_names)
                labels = self.label_mapper.transform(labels_str).to(self.device)
                
                features = self.wrapper.forward(images)
                outputs = self.linear_probe(features)
                
                self.val_metrics.update(outputs, labels)
        
        metrics_dict = self.val_metrics.compute()
        return metrics_dict
    
    def train_with_cached_embeddings(
        self,
        train_loader,
        val_loader,
        cache_dir: str = "./embedding_cache",
        epochs: int = 10,
        lr: float = 0.001,
        batch_size: int = 256,
        force_recompute: bool = False,
        data_path: str = None
    ):
        """
        Train linear probe using cached embeddings for improved performance.
        """
        cache = EmbeddingCache(cache_dir, self.architecture, self.ckpt_path, data_path=data_path)
        
        train_embeddings, train_labels_str = compute_and_cache_embeddings(
            self, train_loader, cache, split="train", 
            force_recompute=force_recompute, class_names=self.class_names
        )
        
        val_embeddings, val_labels_str = compute_and_cache_embeddings(
            self, val_loader, cache, split="val", 
            force_recompute=force_recompute, class_names=self.class_names
        )

        train_labels = self.label_mapper.transform(train_labels_str)
        val_labels = self.label_mapper.transform(val_labels_str)
        
        if is_main_process():
            print(f"\nTraining with {len(train_labels)} cached training embeddings")
            print(f"Validating with {len(val_labels)} cached validation embeddings")
        
        val_f1_macro, val_f1_micro = train_linear_probe_from_embeddings(
            self,
            train_embeddings,
            train_labels,
            val_embeddings,
            val_labels,
            epochs=epochs,
            lr=lr,
            batch_size=batch_size
        )
        
        return {"macro": val_f1_macro, "micro": val_f1_micro}

    def get_dataloaders(self, args):
        """
        Create train/val dataloaders using the pipeline transform.
        Returns: train_loader, val_loader, dataset_for_label_mapping
        """
        transform = self.transform

        if args.dataset_type == "aqqua":
            if is_main_process():
                print(f"Loading AqQua dataset from {args.data_path}")

            lmdb_files = list(Path(args.data_path).rglob("*.lmdb"))
            if not lmdb_files:
                raise FileNotFoundError(f"No .lmdb files found in {args.data_path}")

            cutoff = int(0.8 * len(lmdb_files))
            train_files = lmdb_files[:cutoff]
            val_files = lmdb_files[cutoff:]

            dataset = AqQuaDatasetMap(
                lmdb_files=lmdb_files,
                transform=transform,
                return_metadata=True
            )
            train_dataset = AqQuaDatasetMap(train_files, transform=transform, return_metadata=True)
            val_dataset   = AqQuaDatasetMap(val_files,   transform=transform, return_metadata=True)

            train_loader = make_aqqua_dataloader(
                dataset=train_dataset,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                sampler_type="random",
            )
            val_loader = make_aqqua_dataloader(
                dataset=val_dataset,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                sampler_type="random",
            )
            return train_loader, val_loader, dataset

        elif args.dataset_type == "imagefolder":
            if is_main_process():
                print(f"Loading ImageFolder dataset from {args.data_path}")

            train_dir = os.path.join(args.data_path, "train")
            val_dir   = os.path.join(args.data_path, "test")

            train_dataset = ImageFolder(train_dir, transform=transform)
            val_dataset   = ImageFolder(val_dir,   transform=transform)
            dataset = train_dataset

            if dist.is_initialized():
                train_sampler = DistributedSampler(train_dataset, shuffle=True)
                val_sampler = DistributedSampler(val_dataset, shuffle=False)
                shuffle_train = False
            else:
                train_sampler = None
                val_sampler = None
                shuffle_train = True

            train_loader = DataLoader(
                train_dataset,
                batch_size=args.batch_size,
                sampler=train_sampler,
                shuffle=shuffle_train,
                num_workers=args.num_workers,
                pin_memory=True,
            )
            val_loader = DataLoader(
                val_dataset,
                batch_size=args.batch_size,
                sampler=val_sampler,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=True,
            )
            return train_loader, val_loader, dataset

        else:
            raise ValueError(f"Unknown dataset type: {args.dataset_type}")

def build_dinov3_checkpoints(eval_dir: str, kwargs: dict) -> list[dict]:
    """Builds the checkpoint list for simdino from an eval directory."""

    print([
        {
            'path': ckpt['path'],
            'format': 'rgb',
            'step': ckpt['step'],   # carry step through for run_name
            'kwargs': kwargs
        }
        for ckpt in get_sorted_checkpoints(eval_dir)
    ])
    return [
        {
            'path': ckpt['path'],
            'format': 'rgb',
            'step': ckpt['step'],   # carry step through for run_name
            'kwargs': kwargs
        }
        for ckpt in get_sorted_checkpoints(eval_dir)
    ]

if __name__ == "__main__":
    # Parse arguments
    parser = argparse.ArgumentParser(description="Linear Probe Evaluation")
    parser.add_argument("--data_path", type=str, default="/p/project1/hai_aqqua/lechtenboerger1/data",
                        help="Path to dataset (folder with lmdb files for aqqua, or root folder for imagefolder)")
    parser.add_argument("--dataset_type", type=str, default="imagefolder", choices=["aqqua", "imagefolder"],
                        help="Type of dataset to use")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--cache_dir", type=str, default="/fast/project/HFMI_AqQua/masterthesis_nick/embedding_cache/ZooCam")
    
    args = parser.parse_args()

    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    csv_path = "benchmark_results.csv"

    if is_main_process():
        print(f"Current working directory: {os.getcwd()}")
        print(f"Initialized distributed: rank {rank} / world_size {world_size}")
        print(f"Using dataset: {args.dataset_type} at {args.data_path}")

 
    checkpoints = {

        # 'simdino': [
        #     # {
        #     # 'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/simdino/original/vitl16_reg4_SimDINOv2_100ep.pth',
        #     # 'format': 'rgb',
        #     # 'kwargs': {'output_dir': '/home/nick.lechtenboerger/Beyond-DinoV2/output_dir', 'config_file': '/home/nick.lechtenboerger/Beyond-DinoV2/SimDINO/simdinov2/configs/train/vitl14.yaml'}
        #     # },
        #     {
        #     'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/simdino/main/eval/training_12499/teacher_checkpoint_12449.pth',
        #     'format': 'rgb',
        #     'kwargs': {'output_dir': '/home/nick.lechtenboerger/Beyond-DinoV2/output_dir', 'config_file': '/home/nick.lechtenboerger/Beyond-DinoV2/SimDINO/simdinov2/configs/train/vitl14.yaml'}
        #     },
        #     {
        #     'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/simdino/main/eval/training_24999/teacher_checkpoint_24999.pth',
        #     'format': 'rgb',
        #     'kwargs': {'output_dir': '/home/nick.lechtenboerger/Beyond-DinoV2/output_dir', 'config_file': '/home/nick.lechtenboerger/Beyond-DinoV2/SimDINO/simdinov2/configs/train/vitl14.yaml'}
        #     }
        # ],
    
        # 'barlowtwins': [
        #     {
        #         'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/barlow/original/barlow_resnet50.pth',
        #         'format': 'rgb',
        #     }
        # ],

        # 'ijepa': [
        #     # {
        #     # 'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/ijepa/original/ijepa-IN1K-vit.h.14-300e.pth.tar',
        #     # 'format': 'rgb',
        #     # 'kwargs': {'config': '/home/nick.lechtenboerger/Beyond-DinoV2/iJEPA/configs/in1k_vit_h_14_ep300_mdc.yaml', "grayscale": False, 'embed_dim': 1280}
        #     # },
        #     # {
        #     # 'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/ijepa/testing/output/jepa-latest.pth.tar',
        #     # 'format': 'rgb',
        #     # 'kwargs': {'config': '/home/nick.lechtenboerger/Beyond-DinoV2/iJEPA/configs/in1k_vit_h_14_ep300_mdc.yaml', "grayscale": False, 'embed_dim': 1280}
        #     # },
        #     {
        #     'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/ijepa/main_continued/jepa-ep50.pth.tar',
        #     'format': 'rgb',
        #     'kwargs': {'config': '/home/nick.lechtenboerger/Beyond-DinoV2/iJEPA/configs/in1k_vit_h_14_ep300_mdc.yaml', "grayscale": False, 'embed_dim': 1280}
        #     },
        #     {
        #     'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/ijepa/main_continued/jepa-ep250.pth.tar',
        #     'format': 'rgb',
        #     'kwargs': {'config': '/home/nick.lechtenboerger/Beyond-DinoV2/iJEPA/configs/in1k_vit_h_14_ep300_mdc.yaml', "grayscale": False, 'embed_dim': 1280}
        #     },
        #                 {
        #     'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/ijepa/main/jepa-ep50.pth.tar',
        #     'format': 'rgb',
        #     'kwargs': {'config': '/home/nick.lechtenboerger/Beyond-DinoV2/iJEPA/configs/in1k_vit_h_14_ep300_mdc.yaml', "grayscale": False, 'embed_dim': 1280}
        #     },
        #     {
        #     'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/ijepa/main/jepa-ep250.pth.tar',
        #     'format': 'rgb',
        #     'kwargs': {'config': '/home/nick.lechtenboerger/Beyond-DinoV2/iJEPA/configs/in1k_vit_h_14_ep300_mdc.yaml', "grayscale": False, 'embed_dim': 1280}
        #     }
        # ],

        # 'swav': [
        #     {
        #         'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/swav/original/swav_800ep_pretrain.pth.tar',
        #         'format': 'rgb',
        #     },
        #     {
        #         'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/swav/main/ckp-60.pth',
        #         'format': 'rgb',
        #     },
        #     {
        #         'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/swav/scratch/ckp-40.pth',
        #         'format': 'rgb',
        #     }
        # ],
        

        # 'dinov2': [
        #     # {
        #     #     'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/dinov2/big_imgs/81516_4gpu_pre_25012026_204213_vit_small/my_clean_model.pth',
        #     #     'format': 'rgb',
        #     #     'kwargs': {'config': '/home/nick.lechtenboerger/AqQua_DinoV2/dinov2/configs/eval/vits14_reg4_pretrain.yaml', 'default_config': '/home/nick.lechtenboerger/AqQua_DinoV2/dinov2/configs/ssl_default_config.yaml'}
        #     # },
        #     {
        #         'path': '/home/nick.lechtenboerger/AqQua_DinoV2/logs/82349_4gpu_pre_27012026_114019_vit_small/model_0001799.rank_3.pth',
        #         'format': 'rgb',
        #         'kwargs': {'config': '/home/nick.lechtenboerger/AqQua_DinoV2/dinov2/configs/eval/vits14_reg4_pretrain.yaml', 'default_config': '/home/nick.lechtenboerger/AqQua_DinoV2/dinov2/configs/ssl_default_config.yaml'}
        #     },
            # {
            #     'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/dinov2/dinov2_vitl14_reg4_pretrain.pth',
            #     'format': 'rgb',
            #     'kwargs': {'config': '/home/nick.lechtenboerger/AqQua_DinoV2/dinov2/configs/eval/vitl14_reg4_pretrain.yaml', 'default_config': '/home/nick.lechtenboerger/AqQua_DinoV2/dinov2/configs/ssl_default_config.yaml'}
            # },
            # {
            #     'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/dinov2/dinov2_vitl14_pretrain.pth',
            #     'format': 'rgb',
            #     'kwargs': {'config': '/home/nick.lechtenboerger/AqQua_DinoV2/dinov2/configs/eval/vitl14_pretrain.yaml', 'default_config': '/home/nick.lechtenboerger/AqQua_DinoV2/dinov2/configs/ssl_default_config.yaml'}
            # },
            # {
            # 'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/dinov2/dinov2_vitg14_reg4_pretrain.pth',
            # 'format': 'rgb',
            # 'kwargs': {'config': '/home/nick.lechtenboerger/AqQua_DinoV2/dinov2/configs/eval/vitg14_reg4_pretrain.yaml', 'default_config': '/home/nick.lechtenboerger/AqQua_DinoV2/dinov2/configs/ssl_default_config.yaml'}
            # }
        # ],

        # 'lejepa': [
        #     {
        #         'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/leJepa/checkpoint_epoch_50.pt',
        #         'format': 'rgb',
        #         'kwargs': {'proj_dim': 16, 'img_size': 128}
        #     },
        #     {
        #         'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/leJepa/checkpoint_epoch_100.pt',
        #         'format': 'rgb',
        #         'kwargs': {'proj_dim': 16, 'img_size': 128}
        #     }
        # ],

        # 'lejepa': [
        #     {
        #         'path': '/home/nick.lechtenboerger/Beyond-DinoV2/checkpoint_epoch_run2_50.pt',
        #         'format': 'rgb',
        #         'kwargs': {'proj_dim': 1024, 'img_size': 224}
        #     },
        #     {
        #         'path': '/home/nick.lechtenboerger/Beyond-DinoV2/checkpoint_epoch_run2_100.pt',
        #         'format': 'rgb',
        #         'kwargs': {'proj_dim': 1024, 'img_size': 224}
        #     }
        # ],




        # 'simclr': [
            # {
            #     'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/simclr/original/simclr_checkpoint_100.tar',
            #     'format': 'rgb'
            # },
            # {
            #     'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/simclr/testing/checkpoint_10.tar',
            #     'format': 'rgb'
            # },
            # {
            #     'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/simclr/testing/checkpoint_50.tar',
            #     'format': 'rgb'
            # },
            # {
            #     'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/simclr/testing/checkpoint_99.tar',
            #     'format': 'rgb'
            # },
            # {
            #     'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/simclr/scratch/checkpoint_1.tar',
            #     'format': 'rgb'
            # },
            # {
            #     'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/simclr/scratch/checkpoint_10.tar',
            #     'format': 'rgb'
            # },
            # {
            #     'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/simclr/scratch/checkpoint_50.tar',
            #     'format': 'rgb'
            # },
            # {
            #     'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/simclr/scratch/checkpoint_99.tar',
            #     'format': 'rgb'
            # },
        # ],

        # 'dinov3':
        #     build_dinov3_checkpoints("/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/dinov3/testing7/ckpt/", {'config_file': '/home/nick.lechtenboerger/Beyond-DinoV2/dinov3/dinov3/configs/train/dinov3_vitl_pretrain_no_weights.yaml'}),
        #     # {
        #     #     'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/dinov3/original/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth',
        #     #     'format': 'rgb'
        #     # },
        #     # {
        #     #     'path': Path("/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/dinov3/testing2/ckpt/4999"),
        #     #     'format': 'rgb',
        #     #     'kwargs': {'config_file': '/home/nick.lechtenboerger/Beyond-DinoV2/DinoV3/dinov3/configs/train/dinov3_vit7b16_no_weights.yaml'}
        #     # },
        #     # {
        #     #     'path': "/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/dinov3/testing6/ckpt/999/teacher.pt",
        #     #     'format': 'rgb',
        #     #     'kwargs': {'config_file': '/home/nick.lechtenboerger/Beyond-DinoV2/dinov3/dinov3/configs/train/dinov3_vitl_pretrain_no_weights.yaml'}
        #     # },
        #     # {
        #     #     'path': "/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/dinov3/original/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
        #     #     'format': 'rgb',
        #     #     'kwargs': {'config_file': '/home/nick.lechtenboerger/Beyond-DinoV2/dinov3/dinov3/configs/train/dinov3_vitl_pretrain_no_weights.yaml'}
        #     # }

        'dinov3': [
            {
                'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/dinov3/testingbig/ckpt/999/teacher.pt',
                'format': 'rgb',
                'kwargs': {'config_file': '/home/nick.lechtenboerger/Beyond-DinoV2/dinov3/dinov3/configs/train/dinov3_vit7b16_pretrain_main_no_weights.yaml'}
            },
            {
                'path': '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/dinov3/testingbig/ckpt/6999/teacher.pt',
                'format': 'rgb',
                'kwargs': {'config_file': '/home/nick.lechtenboerger/Beyond-DinoV2/dinov3/dinov3/configs/train/dinov3_vit7b16_pretrain_main_no_weights.yaml'}
            },
        ]
        

        # 'mae':[
        # # {
        # #     "path": '/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/mae/original/mae_pretrain_vit_huge.pth',
        # #     "format": 'rgb',
        # #     "kwargs": {"arch": 'vit_huge_patch14', "in_chans": 3}
        # # },
        # {
        #     'path': "/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/mae/testing/checkpoint-90696-epoch8.pth",
        #     'format': 'rgb',
        #     "kwargs": {"arch": 'vit_huge_patch14', "in_chans": 3}
        # },
        # {
        #     'path': "/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/mae/main/checkpoint-94571-epoch2.pth",
        #     'format': 'rgb',
        #     "kwargs": {"arch": 'vit_huge_patch14', "in_chans": 3}
        # },
        # ]
    }
    
    results = {}


        
    for arch_name, ckpt_list in checkpoints.items():
        for i, ckpt_info in enumerate(ckpt_list):
            run_name = f"{arch_name}_{i}"
            if is_main_process():
                print(f"\n=== Benchmarking {arch_name} {run_name} ===")
        # os.environ["WANDB_MODE"] = "offline"
                wandb.init(
                    project="Beyond-DinoV3",
                    name=f"linear_{os.getpid()}_{run_name}",
                    config={
                        "batch_size": args.batch_size,
                        "num_workers": args.num_workers,
                        "epochs": args.epochs,
                        "learning_rate": 0.001,
                        "architectures": list(checkpoints.keys()),
                        "dataset": args.dataset_type
                    },
                    reinit=True
                )
            
            ckpt_path = ckpt_info['path']
            color_format = ckpt_info['format']
            kwargs = ckpt_info.get("kwargs", {})
            print(f"Using checkpoint: {ckpt_path} with color format: {color_format} and kwargs: {kwargs}")

            pipeline = SSLBenchmarkPipeline(
                checkpoint_path=ckpt_path,
                architecture=arch_name,
                local_rank=local_rank,
                color_format=color_format,
                **kwargs
            )

            train_loader, val_loader, full_dataset = pipeline.get_dataloaders(args)
            
            # Create mapping (handles both explicit classes from ImageFolder and scanning for AqQua)
            pipeline.create_label_mapping(full_dataset)

            if dist.is_initialized():
                dist.barrier()
            
            metrics = pipeline.train_with_cached_embeddings(
                train_loader=train_loader,
                val_loader=val_loader,
                cache_dir=args.cache_dir,
                epochs=args.epochs,
                lr=0.001,
                batch_size=args.batch_size,
                force_recompute=False,
                data_path=args.data_path
            )
            
            results[run_name] = metrics
            if is_main_process():
                append_result_to_csv(
                    csv_path,
                    ckpt_path,
                    args.data_path,
                    metrics
                )

    if is_main_process():
        print("\n=== Final Results ===")
        for run_name, metrics in results.items():
            print(f"\n{run_name}:")
            print(f"  F1 Micro: {metrics.get('micro', 0):.4f}")
            print(f"  F1 Macro: {metrics.get('macro', 0):.4f}")

    
    if dist.is_initialized():
        dist.destroy_process_group()