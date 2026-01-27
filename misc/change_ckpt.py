import torch
import torch.distributed as dist
import os
import argparse

def convert(input_path, output_path):
    # Initialize a "fake" distributed environment on CPU
    # This satisfies the "world_size" check inside the checkpoint
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()

    print(f"Rank {rank}: Loading checkpoint...")
    
    # Load the checkpoint to CPU
    # Because world_size matches the save time (4), this will now succeed
    checkpoint = torch.load(input_path, map_location="cpu", weights_only=False)

    # The structure depends on how it was saved. 
    # Usually 'model' or 'teacher' key holds the weights.
    if "model" in checkpoint:
        state_dict = checkpoint["model"]
    elif "teacher" in checkpoint:
        state_dict = checkpoint["teacher"]
    else:
        state_dict = checkpoint

    # Create a clean dictionary for the converted weights
    new_state_dict = {}

    for k, v in state_dict.items():
        # If the value is a ShardedTensor, we need to extract the local shard
        # Note: If you only have ONE file (rank 0) and the model was truly sharded, 
        # you might only have 1/4th of the weights. 
        # If the file is huge (full model size), this extraction usually works.
        if isinstance(v, torch.distributed._shard.sharded_tensor.ShardedTensor):
            # Try to get the local tensor or full tensor if available
            # This part can be tricky depending on exact FSDP version used
            # For strict ShardedTensors, we often take the local shard 
            # (Warning: This might result in partial weights if other shards are missing)
            v = v.local_shards()[0].tensor
        
        new_state_dict[k] = v

    # Save only on Rank 0
    if rank == 0:
        print(f"Saving consolidated checkpoint to {output_path}...")
        # Wrap it in a dict if your code expects keys like 'model'
        final_ckpt = {"model": new_state_dict} 
        torch.save(final_ckpt, output_path)
        print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="Path to input sharded checkpoint")
    parser.add_argument("--output", type=str, default="converted_model.pth", help="Path to output standard checkpoint")
    args = parser.parse_args()
    
    convert(args.input, args.output)