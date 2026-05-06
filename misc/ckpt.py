import torch
import sys
from pathlib import Path


ckpt_path =Path("/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/mae/main/checkpoint-94627-epoch20.pth")
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

state_dict = ckpt.get("model", ckpt)

for k, v in state_dict.items():
    print(f"{k:60s} {str(v.shape):30s} {v.dtype}")


ckpt_path =Path("/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/mae/original/mae_pretrain_vit_base_full.pth")
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

state_dict = ckpt.get("model", ckpt)
print("\n\n" + "="*80 + "\n\n")
for k, v in state_dict.items():
    print(f"{k:60s} {str(v.shape):30s} {v.dtype}")