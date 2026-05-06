import os
import torch
import time
import torch.nn as nn
from pathlib import Path
from typing import Dict, Tuple, Optional, List
from abc import ABC, abstractmethod
import torch.nn.functional as F

from omegaconf import OmegaConf
import yaml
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
from SimCLR.simclr.modules.identity import Identity

from dinov3.eval.setup import setup_and_build_model as dinov3_setup_and_build_model
from dinov3.checkpointer import init_model_from_checkpoint_for_evals
from SimDINO.simdinov2.eval.setup import setup_and_build_model as simdino_setup_and_build_model

from swav.src.resnet50 import resnet50
from iJEPA.src.helper import init_model
import MAE.models_vit as models_vit
from LeJEPA.lejepa.train import ViTEncoder
from LeJEPA.lejepa.minimal import ViTEncoder as LeJEPA_ViTEncoderSmall

import h5py
from torch.utils.data import Dataset, DataLoader
from torchmetrics import Accuracy, F1Score, Recall, Precision, MetricCollection
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score, MulticlassRecall, MulticlassPrecision

pwd = os.getcwd()

class SSLArchitectureWrapper(ABC):
    """Base class for SSL architecture wrappers."""
    def __init__(self, checkpoint_path: str, device: str = "cuda", **kwargs):
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.model = None
        self.embed_dim = None
        self.use_cls_token_only = kwargs.get("use_cls_token_only", True)
        self.args = kwargs

        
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

    def load_model(self):
        self.model = get_resnet('resnet50', pretrained=False)
        self.model.fc = Identity()
        checkpoint = torch.load(self.checkpoint_path, weights_only=False)
        state_dict = checkpoint.get('state_dict', checkpoint)
        new_state_dict = {}
        for k, v in state_dict.items():
            name = k.replace("module.", "")
            name = name.replace("encoder.", "")
            new_state_dict[name] = v
        self.model.load_state_dict(new_state_dict,strict=False)
        self.embed_dim = 2048
        self.model.eval()
        self.model.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = self.model(x)
        return features


class DINOv2Wrapper(SSLArchitectureWrapper):

    def load_model(self):
        config_path = self.args["config"]
        default_cfg_path = self.args["default_config"]
        config = OmegaConf.load(config_path)
        default_cfg = OmegaConf.load(default_cfg_path)
        config = OmegaConf.merge(default_cfg, config)
        print("keys" + str(config.keys()))
        self.model = build_model_for_eval(config, self.checkpoint_path)

        if hasattr(self.model, 'embed_dim'):
            self.embed_dim = self.model.embed_dim * 5
        else:
            self.embed_dim = 384
        
        extraction_mode = "cls_token_only" if self.use_cls_token_only else "current_implementation"
        print(f"DINOv2 feature extraction mode: {extraction_mode}")
        self.model.eval()
        self.model.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            if self.use_cls_token_only:
                output = self.model(x)
                return output['x_norm_clstoken'] if isinstance(output, dict) else output
            else:
                use_n_blocks = 4
                use_avgpool = True
                intermediate_output = self.model.get_intermediate_layers(x, n=use_n_blocks, return_class_token=True)
                output = torch.cat([class_token for _, class_token in intermediate_output], dim=-1)
                
                # Optionally add mean-pooled patch tokens from last layer
                if use_avgpool:
                    output = torch.cat(
                        (
                            output,
                            torch.mean(intermediate_output[-1][0], dim=1),  # patch tokens
                        ),
                        dim=-1,
                    )
                    output = output.reshape(output.shape[0], -1)
                
                return output.float()


class DINOv3Wrapper(SSLArchitectureWrapper):

    def load_model(self):
        args = Namespace()
        args.pretrained_weights = self.checkpoint_path
        args.config_file = self.args["config_file"] #"/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/DinoV3/dinov3/configs/train/dinov3_vit7b16_pretrain.yaml"
        args.num_nodes = 1
        args.arch = None
        args.patch_size = None
        args.output_dir = "/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/dinov3/testingbig/"
        args.opts = []

        self.model, autocast_dtype = dinov3_setup_and_build_model(
                config_file=args.config_file,
                output_dir=args.output_dir,
                pretrained_weights=args.pretrained_weights
            )

        if self.use_cls_token_only:
            self.embed_dim = self.model.embed_dim
        else:   
            self.embed_dim = self.model.embed_dim * 5


        self.model.eval()
        self.model.to(self.device)
        
        extraction_mode = "cls_token_only" if self.use_cls_token_only else "current_implementation"
        print(f"DINOv3 feature extraction mode: {extraction_mode}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            if self.use_cls_token_only:
                output = self.model(x)
                return output['x_norm_clstoken'] if isinstance(output, dict) else output
            else:
                use_n_blocks = 4
                use_avgpool = True
                intermediate_output = self.model.get_intermediate_layers(x, n=use_n_blocks, return_class_token=True)
                output = torch.cat([class_token for _, class_token in intermediate_output], dim=-1)
                
                # Optionally add mean-pooled patch tokens from last layer
                if use_avgpool:
                    output = torch.cat(
                        (
                            output,
                            torch.mean(intermediate_output[-1][0], dim=1),  # patch tokens
                        ),
                        dim=-1,
                    )
                    output = output.reshape(output.shape[0], -1)
                
                return output.float()


class SimDINOWrapper(SSLArchitectureWrapper):  

    def load_model(self):
        args = Namespace()
        args.pretrained_weights = self.checkpoint_path
        args.config_file = self.args["config_file"]
        args.base_config = "/home/nick.lechtenboerger/Beyond-DinoV2/SimDINO/simdinov2/configs/ssl_default_config"
        args.num_nodes = 1
        args.arch = None
        args.patch_size = None
        args.output_dir = self.args["output_dir"]
        args.disable_dist = True
        args.opts = []

        self.model, _, _ = simdino_setup_and_build_model(args)

        if self.use_cls_token_only:
            self.embed_dim = self.model.embed_dim
        else:   
            self.embed_dim = self.model.embed_dim * 5

        self.model.eval()
        self.model.to(self.device)
        
        extraction_mode = "cls_token_only" if self.use_cls_token_only else "current_implementation"
        print(f"SimDINO feature extraction mode: {extraction_mode}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            if self.use_cls_token_only:
                output = self.model(x)
                return output['x_norm_clstoken'] if isinstance(output, dict) else output
            else:
                use_n_blocks = 4
                use_avgpool = True
                intermediate_output = self.model.get_intermediate_layers(x, n=use_n_blocks, return_class_token=True)
                output = torch.cat([class_token for _, class_token in intermediate_output], dim=-1)
                
                # Optionally add mean-pooled patch tokens from last layer
                if use_avgpool:
                    output = torch.cat(
                        (
                            output,
                            torch.mean(intermediate_output[-1][0], dim=1),  # patch tokens
                        ),
                        dim=-1,
                    )
                    output = output.reshape(output.shape[0], -1)
                
                return output.float()

class MAEWrapper(SSLArchitectureWrapper):

    def load_model(self):

        model_arch  = self.args["arch"]  # e.g., 'vit_huge_patch14'
        print(f"Loading MAE model architecture: {model_arch}")
        self.model = models_vit.__dict__[model_arch](
            global_pool=False,
            in_chans=self.args["in_chans"]
        )
        checkpoint = torch.load(self.checkpoint_path, map_location='cpu', weights_only=False)
        self.model.load_state_dict(checkpoint['model'], strict=False)
        self.embed_dim = self.model.embed_dim

        self.model.eval()
        self.model.to(self.device)
        print(f"MAE model loaded with embedding dimension {self.embed_dim}")
        print("device:", self.device)
        print("args:", self.args)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = self.model.forward_features(x)
        return features


class iJEPAWrapper(SSLArchitectureWrapper):

    def load_model(self):
        grayscale = self.args['grayscale']
        params = None
        with open(self.args["config"], 'r') as y_file:
            params = yaml.load(y_file, Loader=yaml.FullLoader)
        self.model, _ = init_model(
            device=self.device,
            patch_size=params['mask']['patch_size'],
            model_name=params['meta']['model_name'],
            crop_size=params['data']['crop_size'],
            pred_depth=params['meta']['pred_depth'],
            pred_emb_dim=params['meta']['pred_emb_dim'],
            grayscale=grayscale
        )


        checkpoint = torch.load(self.checkpoint_path, map_location=torch.device(self.device))
        state_dict = checkpoint.get('state_dict', checkpoint)
        new_state_dict = {}
        for k, v in state_dict["encoder"].items():
            name = k.replace("module.", "")
            #name = name.replace("encoder.", "")
            new_state_dict[name] = v
        print(new_state_dict.keys())
        self.model.load_state_dict(new_state_dict, strict=True)
        self.embed_dim = self.args['embed_dim']

        self.model.eval()
        self.model.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = self.model(x)
        return features.mean(dim=1) # i JEPA does not have a cls token

class BarlowTwinsWrapper(SSLArchitectureWrapper):

    def load_model(self):
        self.model = get_resnet('resnet50', pretrained=False)
        self.model.fc = Identity()
        checkpoint = torch.load(self.checkpoint_path, weights_only=False)
        state_dict = checkpoint.get('state_dict', checkpoint)
        new_state_dict = {}
        for k, v in state_dict.items():
            name = k.replace("module.", "")
            name = name.replace("backbone.", "")
            new_state_dict[name] = v
        self.model.load_state_dict(new_state_dict,strict=False)
        self.embed_dim = 2048
        self.model.eval()
        self.model.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = self.model(x)
        return features

class LeJEPAWrapper(SSLArchitectureWrapper):

    def load_model(self):
        self.model = ViTEncoder(proj_dim=self.args['proj_dim'])
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint 

        new_state_dict = {}
        for k, v in state_dict.items():
            name = k.replace("module.", "")
            new_state_dict[name] = v

        try:
            self.model.load_state_dict(new_state_dict, strict=True)
            print("Successfully loaded model weights.")
        except RuntimeError as e:
            print(f"Error loading weights: {e}, check proj dim")
        
        self.embed_dim = self.args['proj_dim'] *2
        self.model.eval()
        self.model.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x = x.unsqueeze(1) # only one view
            emb, proj = self.model(x)
        return emb
    

class LeJEPAWrapperSmall(SSLArchitectureWrapper):

    def load_model(self):
        self.model = LeJEPA_ViTEncoderSmall(img_size=self.args['img_size'], proj_dim=self.args['proj_dim'])
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint 

        new_state_dict = {}
        for k, v in state_dict.items():
            name = k.replace("module.", "")
            new_state_dict[name] = v

        try:
            self.model.load_state_dict(new_state_dict, strict=True)
            print("Successfully loaded model weights.")
        except RuntimeError as e:
            print(f"Error loading weights: {e}, check proj dim")
        
        self.embed_dim = 512
        self.model.eval()
        self.model.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x = x.unsqueeze(1) # only one view
            emb, proj = self.model(x)
        return emb
    

class SwAVWrapper(SSLArchitectureWrapper):

    def load_model(self):
        self.embed_dim = 128 #TODO
        self.model = resnet50(
        normalize=True,
        hidden_mlp=2048,
        output_dim=128,
        nmb_prototypes=3000,
        )
        
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
        new_state_dict = {}
        for k, v in state_dict.items():
            name = k.replace("module.", "")
            new_state_dict[name] = v

        self.model.load_state_dict(new_state_dict, strict=True)
        self.model.eval()
        self.model.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            emb = self.model(x)
        return emb[0]