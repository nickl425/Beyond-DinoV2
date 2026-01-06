import os
import torch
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


class SSLArchitectureWrapper(ABC):
    """Base class for SSL architecture wrappers."""
    def __init__(self, checkpoint_path: str, device: str = "cuda"):
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.model = None
        self.embed_dim = None
        
    @abstractmethod
    def load_model(self):
        """Load model from checkpoint."""
        pass
    
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from input."""
        pass
    
    def get_embedding_dim(self) -> int:
        """Return embedding dimension."""
        return self.embed_dim


class SimCLRWrapper(SSLArchitectureWrapper):
    """Wrapper for SIMCLR"""
    def load_model(self):
        self.model = get_grayscale_resnet('resnet50', pretrained=False)
        self.model.load_state_dict(torch.load(self.checkpoint_path))
        self.embed_dim = 2048
        self.model.eval()
        self.model.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = self.model(x)
        return features


class DINOv2Wrapper(SSLArchitectureWrapper):
    """Wrapper for DINO v2 models."""   
    def load_model(self):
        config_path = "/p/project1/hai_aqqua/lechtenboerger1/AqQua_DinoV2/dinov2/configs/train/vits14_rgb.yaml"
        config = OmegaConf.load(config_path)
        default_cfg = OmegaConf.create(dinov2_default_config)
        config = OmegaConf.merge(default_cfg, config)

        self.model = build_model_for_eval(config, self.checkpoint_path)

        if hasattr(self.model, 'embed_dim'):
            self.embed_dim = self.model.embed_dim
        else:
            self.embed_dim = 384

        self.model.eval()
        self.model.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            output = self.model(x)
        return output['x_norm_clstoken'] if isinstance(output, dict) else output


class DINOv3Wrapper(SSLArchitectureWrapper):
    """Wrapper for DINO v3 models."""
    def load_model(self):
        args = Namespace()
        args.pretrained_weights = self.checkpoint_path
        args.config_file = "/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/DinoV3/dinov3/configs/train/dinov3_vit7b16_pretrain.yaml"
        args.num_nodes = 1
        args.arch = None
        args.patch_size = None
        args.output_dir = "/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/output_dir"
        args.opts = []

        self.model, autocast_dtype = dinov3_setup_and_build_model(
            config_file=args.config_file,
            output_dir=args.output_dir,
            pretrained_weights=args.pretrained_weights
        )

        if hasattr(self.model, 'embed_dim'):
            self.embed_dim = self.model.embed_dim
        else:
            self.embed_dim = 384

        self.model.eval()
        self.model.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            output = self.model(x)
        return output['x_norm_clstoken'] if isinstance(output, dict) else output


class SimDINOWrapper(SSLArchitectureWrapper):  
    def load_model(self):
        args = Namespace()
        args.pretrained_weights = self.checkpoint_path
        args.config_file = "/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/SimDINO/simdinov2/configs/ssl_default_config.yaml"
        args.num_nodes = 1
        args.arch = None
        args.patch_size = None
        args.output_dir = "/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/output_dir"
        args.opts = []

        self.model, autocast_dtype = SimDINO.simdinov2.eval.setup_and_build_model(args)

        if hasattr(self.model, 'embed_dim'):
            self.embed_dim = self.model.embed_dim
        else:
            self.embed_dim = 384

        self.model.eval()
        self.model.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            output = self.model(x)
        return output['x_norm_clstoken'] if isinstance(output, dict) else output

class MAEWrapper(SSLArchitectureWrapper):
    """Wrapper for MAE models."""
    def load_model(self):
        model_arch = "vit_huge_patch14"
        self.model = models_vit.__dict__[model_arch](
            global_pool=False,
            in_chans=3
        )
        checkpoint = torch.load(self.checkpoint_path, map_location='cpu')
        self.model.load_state_dict(checkpoint['model'], strict=False)
        self.embed_dim = self.model.embed_dim

        self.model.eval()
        self.model.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = self.model.forward_features(x)
        return features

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
        
        # Synchronization barrier before training
        if dist.is_initialized():
            dist.barrier()
        
        # Train and evaluate
        val_acc = pipeline.train_linear_probe(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=5,
            lr=0.001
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