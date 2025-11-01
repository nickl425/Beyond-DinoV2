import os
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Tuple, Optional, List
from abc import ABC, abstractmethod
import torch.nn.functional as F
from aqqua_pytorch_lmdb_dataloader_dev import make_aqqua_dataloader, AqQuaDatasetMap
import torchvision
from torchvision import transforms
import torch.distributed as dist
from argparse import Namespace
import dinov2
from dinov2.eval.setup import setup_and_build_model
import SimDINO
from SimCLR.simclr.modules.resnet import get_resnet, get_grayscale_resnet
from DinoV3.dinov3.eval.setup import setup_and_build_model as dinov3_setup_and_build_model

pwd = os.getcwd()
print("Current working directory:", pwd)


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
        self.embed_dim = 2048  # ResNet50 output dimension

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = self.model(x)
        return features


class DINOv2Wrapper(SSLArchitectureWrapper):
    """Wrapper for DINO v2 models."""
    def load_model(self):
        args = Namespace()
        args.pretrained_weights = self.checkpoint_path
        args.config_file = "/p/project1/hai_aqqua/lechtenboerger1/AqQua_DinoV2/dinov2/configs/train/vits14_rgb.yaml"
        args.num_nodes = 1
        args.arch = None
        args.patch_size = None
        args.output_dir = "/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/output_dir"
        args.opts = []
        
        self.model, autocast_dtype = setup_and_build_model(args)
        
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
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl",
                init_method="env://",
                world_size=int(os.environ.get("WORLD_SIZE", 1)),
                rank=int(os.environ.get("RANK", 0)),
            )
            print(f"Initialized distributed process group: rank {dist.get_rank()} / world_size {dist.get_world_size()}")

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
        # 'simclr': SimCLRWrapper,
        'dinov2': DINOv2Wrapper,
        # 'dinov3': DINOv3Wrapper,
        # 'simdino': SimDINOWrapper,
    }
    
    def __init__(self, checkpoint_path: str, architecture: str, device: str = "cuda"):
        self.architecture = architecture.lower()
        self.device = device
        self.label_mapper = None
        
        if self.architecture not in self.ARCHITECTURE_MAP:
            raise ValueError(f"Unknown architecture: {architecture}. Supported: {list(self.ARCHITECTURE_MAP.keys())}")
        
        wrapper_class = self.ARCHITECTURE_MAP[self.architecture]
        self.wrapper = wrapper_class(checkpoint_path, device)
        self.wrapper.load_model()
        
        self.linear_probe = None  # Will be initialized after label mapping
    
    def create_label_mapping(self, dataloader) -> LabelMapper:
        print("Creating label mapping...")
        all_labels = []
        for batch in dataloader:
            #print(batch[1])
            labels = batch[1]["image-classification"]
            all_labels.extend(labels if isinstance(labels, list) else labels.tolist())
        
        self.label_mapper = LabelMapper().fit(all_labels)
        embed_dim = self.wrapper.get_embedding_dim()
        self.linear_probe = LinearProbe(embed_dim, self.label_mapper.num_classes).to(self.device)
        
        return self.label_mapper
        
    def extract_features(self, dataloader) -> Tuple[torch.Tensor, torch.Tensor]:
        all_features = []
        all_labels = []
        
        for batch in dataloader:
            images = batch[0].to(self.device)
            labels_str = batch[1]["image-classification"]
            
            # Convert string labels to indices
            labels_idx = self.label_mapper.transform(labels_str).to(self.device)
            
            features = self.wrapper.forward(images)
            all_features.append(features.cpu())
            all_labels.append(labels_idx.cpu())
        
        return torch.cat(all_features), torch.cat(all_labels)
    
    def train_linear_probe(self, train_loader, val_loader, epochs: int = 100, lr: float = 0.001):
        optimizer = torch.optim.Adam(self.linear_probe.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        
        best_val_acc = 0.0

        print("Starting linear probe training...")
        
        for epoch in range(epochs):
            self.linear_probe.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch in train_loader:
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
                _, predicted = outputs.max(1)
                train_total += labels.size(0)
                train_correct += predicted.eq(labels).sum().item()
            
            train_acc = 100. * train_correct / train_total
            val_acc = self.evaluate(val_loader)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss/len(train_loader):.4f}, "
                      f"Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%")
        
        return best_val_acc
    
    def evaluate(self, dataloader) -> float:
        self.linear_probe.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in dataloader:
                images = batch[0].to(self.device)
                labels_str = batch[1]["image-classification"]
                labels = self.label_mapper.transform(labels_str).to(self.device)
                
                features = self.wrapper.forward(images)
                outputs = self.linear_probe(features)
                
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        return 100. * correct / total


if __name__ == "__main__":
    image_folder = "/p/project1/hai_aqqua/lechtenboerger1/data"
    crop_size = 224
    batch_size = 256
    num_workers = 96

    transform = torchvision.transforms.Compose([   
        torchvision.transforms.ToTensor(),
        torchvision.transforms.RandomResizedCrop(size=224),        
    ])
    
    lmdb_files = list(Path(image_folder).rglob("*.lmdb"))
    cutoff = int(0.8 * len(lmdb_files))

    train_files = lmdb_files[:cutoff]
    val_files = lmdb_files[cutoff:]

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

    label_loader = make_aqqua_dataloader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        sampler_type="sequential",
    )

    train_loader = make_aqqua_dataloader(
        dataset=train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        sampler_type="sequential",
    )

    val_loader = make_aqqua_dataloader(
        dataset=eval_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        sampler_type="sequential",
    )


    checkpoints = {
        #'ijepa': '/p/project1/hai_aqqua/lechtenboerger1/checkpoints/IN1K-vit.h.14-300e.pth.tar',
        'dinov2': '/p/project1/hai_aqqua/lechtenboerger1/checkpoints/dinov2_vits14_reg4_pretrain.pth',
        #'simclr': '/p/project1/hai_aqqua/lechtenboerger1/checkpoints/simclr_resnet50.pth',
        #'dinov3': '/p/project1/hai_aqqua/lechtenboerger1/checkpoints/dinov3_vits14_pretrain.pth',
    }
    
    results = {}
    
    for arch_name, ckpt_path in checkpoints.items():
        print(f"\n=== Benchmarking {arch_name} ===")
        
        pipeline = SSLBenchmarkPipeline(
            checkpoint_path=ckpt_path,
            architecture=arch_name,
            device="cuda"
        )
        
        pipeline.create_label_mapping(label_loader)
        
        # Train and evaluate
        val_acc = pipeline.train_linear_probe(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=100,
            lr=0.001
        )
        
        results[arch_name] = val_acc
        print(f"{arch_name} Best Validation Accuracy: {val_acc:.2f}%")
    
    print("\n=== Final Results ===")
    for arch, acc in results.items():
        print(f"{arch}: {acc:.2f}%")