import os
pwd = os.getcwd()

print("Current working directory:", pwd)

import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Tuple, Optional, Callable
from abc import ABC, abstractmethod
import torch.nn.functional as F
from aqqua_pytorch_lmdb_dataloader import make_aqqua_dataloader, AqQuaDatasetMap, AqQuaSampler
import torchvision
from torchvision import transforms
import torch.distributed as dist

import yaml
from argparse import Namespace
import dinov2
from dinov2.models import build_model_from_cfg, build_model
from dinov2.eval.setup import setup_and_build_model
import SimDINO
from SimCLR.simclr.modules.resnet import get_resnet, get_grayscale_resnet
from DinoV3.dinov3.eval.setup import setup_and_build_model as dinov3_setup_and_build_model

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
                backend="nccl",       # use "gloo" for CPU or debugging
                init_method="env://", # standard for multi-GPU jobs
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

        self.model, autocast_dtype = dinov3_setup_and_build_model(config_file=args.config_file,output_dir=args.output_dir,pretrained_weights=args.pretrained_weights)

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
        #'simclr': SimCLRWrapper,
        #'ibot': IBOTWrapper,
        #'ijepa': IJEPAWrapper,
        #'dino': DINOWrapper,
        'dinov2': DINOv2Wrapper,
        #'dinov3': DINOv3Wrapper,
        #'simdino': SimDINOWrapper,
    }
    
    def __init__(self, checkpoint_path: str, architecture: str, num_classes: int, device: str = "cuda"):
        self.architecture = architecture.lower()
        self.num_classes = num_classes
        self.device = device
        
        if self.architecture not in self.ARCHITECTURE_MAP:
            raise ValueError(f"Unknown architecture: {architecture}. Supported: {list(self.ARCHITECTURE_MAP.keys())}")
        
        wrapper_class = self.ARCHITECTURE_MAP[self.architecture]
        self.wrapper = wrapper_class(checkpoint_path, device)
        self.wrapper.load_model()
        
        embed_dim = self.wrapper.get_embedding_dim()
        self.linear_probe = LinearProbe(embed_dim, num_classes).to(device)
        
    def extract_features(self, dataloader) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract features from dataset."""
        all_features = []
        all_labels = []
        
        for batch in dataloader:

            images = batch[0].to(self.device)
            labels = batch[1]["image-classification"].to(self.device)

            features = self.wrapper.forward(images)
            all_features.append(features.cpu())
            all_labels.append(labels.cpu())
        # onehot encode labels
        all_labels = F.one_hot(all_labels, num_classes=self.num_classes).float()


        return torch.cat(all_features), torch.cat(all_labels)
    
    def train_linear_probe(self, train_loader, val_loader, epochs: int = 100, lr: float = 0.001):
        """Train linear probe on extracted features."""
        optimizer = torch.optim.Adam(self.linear_probe.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        
        best_val_acc = 0.0
        
        for epoch in range(epochs):
            self.linear_probe.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch in train_loader:
                images = batch[0].to(self.device)
                labels = batch[1]["image-classification"].to(self.device)
                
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
        """Evaluate linear probe."""
        self.linear_probe.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in dataloader:
                if isinstance(batch, dict):
                    images = batch['image'].to(self.device)
                    labels = batch['label'].to(self.device)
                else:
                    images, labels = batch
                    images = images.to(self.device)
                    labels = labels.to(self.device)
                
                features = self.wrapper.forward(images)
                outputs = self.linear_probe(features)
                
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        return 100. * correct / total




if __name__ == "__main__":

    

    image_folder = "/p/scratch/hai_aqqua/aqqua-dataset/processed/IFCB/mvco_TV"
    crop_size = 224
    crop_scale = (0.08, 1.0)
    use_gaussian_blur = True
    use_horizontal_flip = True
    use_color_distortion = True
    color_jitter = 0.4
    batch_size = 256
    num_workers = 8

    transform = torchvision.transforms.Compose(
            [   
                torchvision.transforms.ToPILImage(), 
                torchvision.transforms.RandomResizedCrop(size=224),
                torchvision.transforms.RandomHorizontalFlip(),
                torchvision.transforms.RandomApply([color_jitter], p=0.8),
                torchvision.transforms.ToTensor(),
            ]
        )
    
    lmdb_files = list(Path(image_folder).rglob("*.lmdb"))
    
    dataset = AqQuaDatasetMap(
        lmdb_files=lmdb_files,
        transform=transform,
        read_multiple=1,
    )
    
    train_loader = make_aqqua_dataloader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        sampler_type="sequential",
        read_multiple=10,
        persistent_workers=(num_workers > 0),
    )
    
    # Benchmark multiple checkpoints
    checkpoints = {
        #'ijepa': '/p/project1/hai_aqqua/lechtenboerger1/checkpoints/IN1K-vit.h.14-300e.pth.tar',
        #'dinov2': '/p/project1/hai_aqqua/lechtenboerger1/checkpoints/dinov2_vits14_reg4_pretrain.pth',
        #'simclr': '/p/project1/hai_aqqua/lechtenboerger1/checkpoints/simclr_resnet50.pth',
        'dinov3': '/p/project1/hai_aqqua/lechtenboerger1/checkpoints/dinov3_vits14_pretrain.pth',
    }
    
    num_classes = 10  # Adjust for your downstream task
    results = {}
    
    for arch_name, ckpt_path in checkpoints.items():
        print(f"\n=== Benchmarking {arch_name} ===")
        
        pipeline = SSLBenchmarkPipeline(
            checkpoint_path=ckpt_path,
            architecture=arch_name,
            num_classes=num_classes,
            device="cuda"
        )
        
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