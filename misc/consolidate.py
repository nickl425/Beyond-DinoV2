import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save



outfile = "/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/dinov3/testing2/ckpt/4999/4999_consolidated.pt"
dcp_to_torch_save(
    "/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/dinov3/testing2/ckpt/4999/",
    outfile
)



sd = torch.load(outfile, map_location="cpu", weights_only=False)


model_weights = sd["model"]

total_params = 0
logical_size_bytes = 0
actual_storage_bytes = 0

print(f"{'Key':<50} | {'Dtype':<12} | {'Logical MB':<10} | {'Storage MB':<10}")
print("-" * 90)

for k, v in model_weights.items():
    if isinstance(v, torch.Tensor):
        num_el = v.numel()
        elem_size = v.element_size()
        storage_size = v.untyped_storage().nbytes() # Actual bytes on disk
        
        logical_mb = (num_el * elem_size) / 1024**2
        storage_mb = storage_size / 1024**2
        
        total_params += num_el
        logical_size_bytes += (num_el * elem_size)
        actual_storage_bytes += storage_size
        
        # Print first few to check for Dtype inflation
        if total_params < 1e8: # Just show a few samples
            print(f"{k[:48]:<50} | {str(v.dtype):<12} | {logical_mb:>10.2f} | {storage_mb:>10.2f}")


# Check for storage aliasing
storage_ids = {}
aliased_params = 0

for k, v in model_weights.items():
    if isinstance(v, torch.Tensor):
        sid = v.untyped_storage().data_ptr()
        if sid in storage_ids:
            aliased_params += v.numel()
            print(f"ALIASED: {k} shares storage with {storage_ids[sid]}")
        else:
            storage_ids[sid] = k

print(f"Aliased parameters: {aliased_params / 1e9:.2f}B")

print("-" * 90)
print(f"Total Parameters: {total_params / 1e9:.2f}B")
print(f"Logical Size (Weights only): {logical_size_bytes / 1024**3:.2f} GB")
print(f"Actual Disk Storage Used: {actual_storage_bytes / 1024**3:.2f} GB")
for k, v in list(sd['model'].items())[:5]:
    print(k, v.shape, v.dtype)

torch.save(sd["model"], "/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/dinov3/testing2/ckpt/4999/4999_no_optimizer2.pt")


sd = torch.load(outfile, map_location="cpu", weights_only=False)

# Clone every tensor to get independent, contiguous storage
clean_sd = {k: v.clone() for k, v in sd["model"].items() if isinstance(v, torch.Tensor)}

print(f"Total params: {sum(v.numel() for v in clean_sd.values()) / 1e9:.2f}B")
print(f"Total size: {sum(v.nbytes for v in clean_sd.values()) / 1024**3:.2f} GB")

torch.save(clean_sd, "/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/dinov3/testing2/ckpt/4999/4999_no_optimizer_clean.pt")