import os
import torch
import time
import torch.nn as nn
from pathlib import Path
from typing import Dict, Tuple, Optional, List
from abc import ABC, abstractmethod
import torch.nn.functional as F
from aqqua_pytorch_lmdb_dataloader_dev import make_aqqua_dataloader, AqQuaDatasetMap, AqQuaDatasetIterable

from omegaconf import OmegaConf
from dinov2.configs import dinov2_default_config

import wandb
import torchvision
from torchvision import transforms
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from argparse import Namespace
import dinov2
from dinov2.eval.setup import setup_and_build_model, build_model_for_eval
import SimDINO
from SimCLR.simclr.modules.resnet import get_resnet, get_grayscale_resnet
from DinoV3.dinov3.eval.setup import setup_and_build_model as dinov3_setup_and_build_model
from torchmetrics import Accuracy, F1Score, Recall, Precision, MetricCollection
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score, MulticlassRecall, MulticlassPrecision
import MAE.models_vit as models_vit

pwd = os.getcwd()

import os
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Tuple, Optional, List
import h5py
import numpy as np
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from wrapper import SSLArchitectureWrapper, SimCLRWrapper, DINOv2Wrapper, DINOv3Wrapper, SimDINOWrapper, MAEWrapper

class EmbeddingCache:
    """Cache for storing and retrieving pre-computed embeddings."""
    
    def __init__(self, cache_dir: str, architecture: str):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.architecture = architecture
        self.cache_file = self.cache_dir / f"{architecture}_embeddings.h5"
        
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
                del f[split]  # Remove existing split
            
            grp = f.create_group(split)
            
            # Store embeddings as float16 to save space
            grp.create_dataset('embeddings', 
                             data=embeddings.cpu().numpy().astype(np.float16),
                             compression='gzip', compression_opts=4)
            
            # Store labels as variable-length strings
            dt = h5py.special_dtype(vlen=str)
            grp.create_dataset('labels', data=labels, dtype=dt)
            grp.create_dataset('sample_ids', data=sample_ids, dtype=dt)
            
            # Store metadata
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
    force_recompute: bool = False
) -> Tuple[torch.Tensor, List[str]]:
    """
    Compute embeddings for entire dataset and cache them.
    
    Args:
        pipeline: SSLBenchmarkPipeline instance
        dataloader: DataLoader for the dataset
        cache: EmbeddingCache instance
        split: Name of the split (train/val/test)
        force_recompute: Whether to recompute even if cache exists
    
    Returns:
        Tuple of (embeddings tensor, labels list)
    """
    # Check if cache exists and we don't need to recompute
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
    
    # Compute embeddings
    if is_main_process():
        print(f"Computing embeddings for {split} split...")
    
    all_embeddings = []
    all_labels = []
    all_sample_ids = []
    
    pipeline.wrapper.model.eval()
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, disable=not is_main_process())):
            images = batch[0].to(pipeline.device)
            labels_str = batch[1]["image-classification"]
            
            # Get embeddings
            features = pipeline.wrapper.forward(images)
            
            all_embeddings.append(features.cpu())
            all_labels.extend(labels_str)
            
            # Generate sample IDs (you can modify this based on your needs)
            batch_size = images.shape[0]
            sample_ids = [f"{split}_{batch_idx}_{i}" for i in range(batch_size)]
            all_sample_ids.extend(sample_ids)
            
            if is_main_process() and (batch_idx + 1) % 50 == 0:
                print(f"Processed {batch_idx + 1}/{len(dataloader)} batches")
    
    # Concatenate all embeddings
    embeddings_tensor = torch.cat(all_embeddings, dim=0)
    
    # Save to cache (only on main process to avoid conflicts)
    if is_main_process():
        print(f"Saving {len(all_labels)} embeddings to cache...")
        cache.save_embeddings(embeddings_tensor, all_labels, all_sample_ids, split)
        print("Cache saved successfully!")
    
    # Synchronize all processes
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
        
        # Time data loading (this happens automatically when you iterate)
        data_load_time = time.time() - iter_start
        
        # Time moving to device
        device_start = time.time()
        images = batch[0].to(pipeline.device)
        device_time = time.time() - device_start
        
        # Time forward pass
        forward_start = time.time()
        with torch.no_grad():
            features = pipeline.wrapper.forward(images)
        torch.cuda.synchronize()  # Wait for GPU to finish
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
    
    # Identify bottleneck
    avg_times = {k: sum(v[1:]) / len(v[1:]) if len(v) > 1 else v[0] for k, v in times.items()}
    bottleneck = max(avg_times.items(), key=lambda x: x[1])
    print(f"\n🔴 BOTTLENECK: {bottleneck[0]} ({bottleneck[1]:.3f}s)")
    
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
    
    This is much faster than the original approach since we don't need
    to run forward passes through the SSL model.
    """
    # Create datasets
    train_dataset = EmbeddingDataset(train_embeddings, train_labels)
    val_dataset = EmbeddingDataset(val_embeddings, val_labels)
    
    # Create dataloaders with distributed sampling if needed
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
    best_val_acc = 0.0
    
    if is_main_process():
        print("Starting linear probe training with cached embeddings...")
    
    for epoch in range(epochs):
        # Set epoch for distributed sampler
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
        
        # Aggregate metrics
        if dist.is_initialized():
            train_loss_tensor = torch.tensor([train_loss], device=pipeline.device)
            num_batches_tensor = torch.tensor([num_batches], device=pipeline.device)
            dist.all_reduce(train_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(num_batches_tensor, op=dist.ReduceOp.SUM)
            train_loss = train_loss_tensor.item()
            num_batches = num_batches_tensor.item()
        
        train_metrics_dict = pipeline.train_metrics.compute()
        epoch_train_loss = train_loss / num_batches
        
        # Evaluate
        val_metrics_dict = evaluate_from_embeddings(pipeline, val_loader)
        
        if val_metrics_dict['accuracy'] > best_val_acc:
            best_val_acc = val_metrics_dict['accuracy'].item()
        
        if is_main_process():
            # Log to wandb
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
            print(f" Train Loss: {epoch_train_loss:.4f}")
            print(f" Train Acc: {train_metrics_dict['accuracy'].item()*100:.2f}%")
            print(f" Val Acc: {val_metrics_dict['accuracy'].item()*100:.2f}%")
    
    return best_val_acc * 100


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
    }
    
    def __init__(self, checkpoint_path: str, architecture: str, local_rank: int):
        self.architecture = architecture.lower()
        self.device = f"cuda:{local_rank}"
        self.local_rank = local_rank
        self.label_mapper = None
        
        if self.architecture not in self.ARCHITECTURE_MAP:
            raise ValueError(f"Unknown architecture: {architecture}. Supported: {list(self.ARCHITECTURE_MAP.keys())}")
        
        wrapper_class = self.ARCHITECTURE_MAP[self.architecture]
        self.wrapper = wrapper_class(checkpoint_path, self.device)
        self.wrapper.load_model()
        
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
            print("Creating label mapping from all data...")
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
        
        # Broadcast num_classes to all ranks
        if dist.is_initialized():
            if is_main_process():
                num_classes_tensor = torch.tensor([num_classes], dtype=torch.long, device=self.device)
            else:
                num_classes_tensor = torch.tensor([0], dtype=torch.long, device=self.device)
            
            dist.broadcast(num_classes_tensor, src=0)
            num_classes = num_classes_tensor.item()
            
            # Broadcast label mapping dictionaries
            if is_main_process():
                label_to_idx = self.label_mapper.label_to_idx
            else:
                label_to_idx = None
            
            # Use object list broadcasting
            label_to_idx_list = [label_to_idx]
            dist.broadcast_object_list(label_to_idx_list, src=0)
            
            if not is_main_process():
                self.label_mapper = LabelMapper()
                self.label_mapper.label_to_idx = label_to_idx_list[0]
                self.label_mapper.idx_to_label = {idx: label for label, idx in self.label_mapper.label_to_idx.items()}
                self.label_mapper._is_fitted = True
        
        embed_dim = self.wrapper.get_embedding_dim()
        self.linear_probe = LinearProbe(embed_dim, num_classes).to(self.device)
        
        # Wrap with DDP if distributed
        if dist.is_initialized():
            self.linear_probe = DDP(self.linear_probe, device_ids=[self.local_rank])
        
        # Initialize torchmetrics
        self._initialize_metrics(num_classes)
        
        if is_main_process():
            print(f"Linear probe initialized with {embed_dim} input features and {num_classes} output classes")
        
        return self.label_mapper
    
    def _initialize_metrics(self, num_classes: int):
        """Initialize torchmetrics for training and validation."""
        # Training metrics
        self.train_metrics = MetricCollection({
            'accuracy': MulticlassAccuracy(num_classes=num_classes, average='micro'),
            'f1_micro': MulticlassF1Score(num_classes=num_classes, average='micro'),
            'f1_macro': MulticlassF1Score(num_classes=num_classes, average='macro'),
            'recall_micro': MulticlassRecall(num_classes=num_classes, average='micro'),
            'recall_macro': MulticlassRecall(num_classes=num_classes, average='macro'),
            'precision_micro': MulticlassPrecision(num_classes=num_classes, average='micro'),
            'precision_macro': MulticlassPrecision(num_classes=num_classes, average='macro'),
        }).to(self.device)
        
        # Validation metrics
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
        
        best_val_acc = 0.0
        world_size = dist.get_world_size() if dist.is_initialized() else 1

        if is_main_process():
            print("Starting linear probe training...")
        
        for epoch in range(epochs):
            self.linear_probe.train()
            self.train_metrics.reset()
            
            train_loss = 0.0
            num_batches = 0
                        
            for batch_idx, batch in enumerate(train_loader):
                images = batch[0].to(self.device)
                labels_str = batch[1]["image-classification"]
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
                
                # Update metrics
                self.train_metrics.update(outputs, labels)
                
                # Print progress every 10 batches on main process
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
            
            # Compute metrics (these are already synchronized across ranks)
            train_metrics_dict = self.train_metrics.compute()
            epoch_train_loss = train_loss / num_batches
            
            # Evaluate
            val_metrics_dict = self.evaluate(val_loader)
            
            if val_metrics_dict['accuracy'] > best_val_acc:
                best_val_acc = val_metrics_dict['accuracy'].item()
            
            if is_main_process():
                # Log to wandb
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
                
                # Print summary
                print(f"\nEpoch {epoch+1}/{epochs} Summary:")
                print(f"  Train Loss: {epoch_train_loss:.4f}")
                print(f"  Train Acc: {train_metrics_dict['accuracy'].item()*100:.2f}%")
                print(f"  Train F1 (micro/macro): {train_metrics_dict['f1_micro'].item():.4f} / {train_metrics_dict['f1_macro'].item():.4f}")
                print(f"  Val Acc: {val_metrics_dict['accuracy'].item()*100:.2f}%")
                print(f"  Val F1 (micro/macro): {val_metrics_dict['f1_micro'].item():.4f} / {val_metrics_dict['f1_macro'].item():.4f}")
        
        return best_val_acc * 100  # Return as percentage
    
    def evaluate(self, dataloader) -> Dict[str, torch.Tensor]:
        """Evaluate the model and return all metrics."""
        self.linear_probe.eval()
        self.val_metrics.reset()
        
        with torch.no_grad():
            for batch in dataloader:
                images = batch[0].to(self.device)
                labels_str = batch[1]["image-classification"]
                labels = self.label_mapper.transform(labels_str).to(self.device)
                
                features = self.wrapper.forward(images)
                outputs = self.linear_probe(features)
                
                # Update metrics
                self.val_metrics.update(outputs, labels)
        
        # Compute and return metrics (automatically synchronized across ranks)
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
        force_recompute: bool = False
    ):
        """
        Train linear probe using cached embeddings for improved performance.
        
        This method:
        1. Computes embeddings once for train/val sets
        2. Caches them to disk
        3. Trains the linear probe using cached embeddings (much faster!)
        """
        cache = EmbeddingCache(cache_dir, self.architecture)
        
        # Compute and cache embeddings for training set
        train_embeddings, train_labels_str = compute_and_cache_embeddings(
            self, train_loader, cache, split="train", force_recompute=force_recompute
        )
        
        # Compute and cache embeddings for validation set
        val_embeddings, val_labels_str = compute_and_cache_embeddings(
            self, val_loader, cache, split="val", force_recompute=force_recompute
        )
        
        # Convert labels to indices
        train_labels = self.label_mapper.transform(train_labels_str).to(self.device)
        val_labels = self.label_mapper.transform(val_labels_str).to(self.device)
        
        if is_main_process():
            print(f"\nTraining with {len(train_labels)} cached training embeddings")
            print(f"Validating with {len(val_labels)} cached validation embeddings")
        
        # Train using cached embeddings
        best_val_acc = train_linear_probe_from_embeddings(
            self,
            train_embeddings,
            train_labels,
            val_embeddings,
            val_labels,
            epochs=epochs,
            lr=lr,
            batch_size=batch_size
        )
        
        return best_val_acc


if __name__ == "__main__":
    image_folder = "/p/project1/hai_aqqua/lechtenboerger1/data"
    batch_size = 256
    num_workers = 12

    transform = torchvision.transforms.Compose([   
        torchvision.transforms.ToTensor(),
        torchvision.transforms.RandomResizedCrop(size=224),        
    ])
    
    lmdb_files = list(Path(image_folder).rglob("*.lmdb"))
    cutoff = int(0.8 * len(lmdb_files))

    train_files = lmdb_files[:cutoff]
    val_files = lmdb_files[cutoff:]

    checkpoints = {
        #'ijepa': '/p/project1/hai_aqqua/lechtenboerger1/checkpoints/IN1K-vit.h.14-300e.pth.tar',
        #'dinov2': '/p/project1/hai_aqqua/lechtenboerger1/checkpoints/dinov2_vits14_reg4_pretrain.pth',
        #'simclr': '/p/project1/hai_aqqua/lechtenboerger1/checkpoints/simclr_resnet50.pth',
        #'dinov3': '/p/project1/hai_aqqua/lechtenboerger1/checkpoints/dinov3_vits14_pretrain.pth',
        'mae': '/p/project1/hai_aqqua/lechtenboerger1/checkpoints/mae_pretrain_vit_huge.pth',
    }
    

    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    
    if is_main_process():
        print(f"Current working directory: {os.getcwd()}")
        print(f"Initialized distributed: rank {rank} / world_size {world_size}")

    dataset = AqQuaDatasetMap(
        lmdb_files=lmdb_files,
        transform=transform,
        return_metadata=True,
    )

    train_dataset = AqQuaDatasetMap(
        lmdb_files=train_files,
        transform=transform,
        return_metadata=True,
    )

    eval_dataset = AqQuaDatasetMap(
        lmdb_files=val_files,
        transform=transform,
        return_metadata=True,
    )


    sampler_type = "random"
    
    train_loader = make_aqqua_dataloader(
        dataset=train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        sampler_type=sampler_type,
    )

    val_loader = make_aqqua_dataloader(
        dataset=eval_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        sampler_type=sampler_type,
    )
    
    results = {}


    

    if is_main_process():
        os.environ["WANDB_MODE"] = "offline"  # offline logging
        wandb.init(
            project="Beyond-DinoV3",
            name=f"run_{os.getpid()}_{os.environ.get('LOCAL_RANK', 0)}",
            config={
                "batch_size": batch_size,
                "num_workers": num_workers,
                "epochs": 5,
                "learning_rate": 0.001,
                "architectures": list(checkpoints.keys()),
            },
        )
        
    for arch_name, ckpt_path in checkpoints.items():
        if is_main_process():
            print(f"\n=== Benchmarking {arch_name} ===")
        
        pipeline = SSLBenchmarkPipeline(
            checkpoint_path=ckpt_path,
            architecture=arch_name,
            local_rank=local_rank
        )
        pipeline.create_label_mapping(dataset)

        if is_main_process():
            print("\n" + "="*50)
            print("RUNNING DIAGNOSTIC")
            print("="*50)
            diagnose_bottleneck(pipeline, train_loader, num_batches=20)
        
        # Synchronization barrier before training
        if dist.is_initialized():
            dist.barrier()
        
        # NEW: Use cached embeddings approach for much faster training!
        val_acc = pipeline.train_with_cached_embeddings(
            train_loader=train_loader,
            val_loader=val_loader,
            cache_dir="./embedding_cache",  # Directory to store cached embeddings
            epochs=5,
            lr=0.001,
            batch_size=256,  # Batch size for linear probe training
            force_recompute=False  # Set to True to recompute embeddings
        )
        
        results[arch_name] = val_acc
        
        if is_main_process():
            print(f"{arch_name} Best Validation Accuracy: {val_acc:.2f}%")

    
    if is_main_process():
        print("\n=== Final Results ===")
        for arch, acc in results.items():
            print(f"{arch}: {acc:.2f}%")
    
    # Cleanup
    if dist.is_initialized():
        dist.destroy_process_group()
