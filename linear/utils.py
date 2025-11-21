import json
from collections import Counter
from pathlib import Path
from typing import Dict, List
import torch.distributed as dist

def count_class_occurrences(
    dataloader,
    split_name: str = "train",
    save_dir: str = "./class_distributions"
) -> Dict[str, int]:
    """
    Count absolute occurrences of each class in a dataset.
    
    Args:
        dataloader: DataLoader for the dataset
        split_name: Name of the split (train/val/test)
        save_dir: Directory to save the distribution
    
    Returns:
        Dictionary mapping class labels to their counts
    """
    if is_main_process():
        print(f"\nCounting class occurrences for {split_name} split...")
    
    class_counter = Counter()
    total_samples = 0
    
    for batch_idx, batch in enumerate(dataloader):
        labels_str = batch[1]["image-classification"]
        
        # Update counter
        class_counter.update(labels_str)
        total_samples += len(labels_str)
        
        if is_main_process() and (batch_idx + 1) % 100 == 0:
            print(f"  Processed {batch_idx + 1}/{len(dataloader)} batches, "
                  f"{total_samples} samples, {len(class_counter)} unique classes")
    
    # Convert Counter to regular dict sorted by count (descending)
    class_distribution = dict(sorted(
        class_counter.items(), 
        key=lambda x: x[1], 
        reverse=True
    ))
    
    if is_main_process():
        # Save to file
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        output_file = save_path / f"{split_name}_class_distribution.json"
        with open(output_file, 'w') as f:
            json.dump(class_distribution, f, indent=2)
        
        # Also save summary statistics
        summary = {
            "split": split_name,
            "total_samples": total_samples,
            "num_classes": len(class_distribution),
            "min_samples_per_class": min(class_distribution.values()),
            "max_samples_per_class": max(class_distribution.values()),
            "mean_samples_per_class": total_samples / len(class_distribution),
            "top_10_classes": dict(list(class_distribution.items())[:10]),
            "bottom_10_classes": dict(list(class_distribution.items())[-10:])
        }
        
        summary_file = save_path / f"{split_name}_class_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n{split_name.upper()} Class Distribution Summary:")
        print(f"  Total samples: {total_samples:,}")
        print(f"  Unique classes: {len(class_distribution)}")
        print(f"  Min samples/class: {summary['min_samples_per_class']}")
        print(f"  Max samples/class: {summary['max_samples_per_class']}")
        print(f"  Mean samples/class: {summary['mean_samples_per_class']:.2f}")
        print(f"\n  Saved distribution to: {output_file}")
        print(f"  Saved summary to: {summary_file}")
        
        print(f"\n  Top 10 most frequent classes:")
        for i, (cls, count) in enumerate(list(class_distribution.items())[:10], 1):
            print(f"    {i}. {cls}: {count:,} samples")
    
    return class_distribution


def is_main_process():
    """Check if this is the main process."""
    return not dist.is_initialized() or dist.get_rank() == 0


def analyze_class_imbalance(
    train_distribution: Dict[str, int],
    val_distribution: Dict[str, int],
    save_dir: str = "./class_distributions"
):
    """
    Analyze class imbalance between train and val sets.
    
    Args:
        train_distribution: Class distribution for training set
        val_distribution: Class distribution for validation set
        save_dir: Directory to save the analysis
    """
    if not is_main_process():
        return
    
    print("\n" + "="*60)
    print("CLASS IMBALANCE ANALYSIS")
    print("="*60)
    
    # Find classes only in train or only in val
    train_only = set(train_distribution.keys()) - set(val_distribution.keys())
    val_only = set(val_distribution.keys()) - set(train_distribution.keys())
    common_classes = set(train_distribution.keys()) & set(val_distribution.keys())
    
    print(f"\nClasses only in train: {len(train_only)}")
    if train_only and len(train_only) <= 20:
        print(f"  {list(train_only)}")
    
    print(f"Classes only in val: {len(val_only)}")
    if val_only and len(val_only) <= 20:
        print(f"  {list(val_only)}")
    
    print(f"Common classes: {len(common_classes)}")
    
    # Calculate imbalance ratio for common classes
    if common_classes:
        imbalance_ratios = {}
        for cls in common_classes:
            train_count = train_distribution[cls]
            val_count = val_distribution[cls]
            ratio = train_count / val_count if val_count > 0 else float('inf')
            imbalance_ratios[cls] = {
                "train_count": train_count,
                "val_count": val_count,
                "ratio": ratio
            }
        
        # Sort by ratio
        sorted_ratios = sorted(
            imbalance_ratios.items(),
            key=lambda x: abs(x[1]["ratio"] - 1),
            reverse=True
        )
        
        print(f"\nTop 10 most imbalanced classes (train/val ratio):")
        for i, (cls, stats) in enumerate(sorted_ratios[:10], 1):
            print(f"  {i}. {cls}: {stats['train_count']} train, "
                  f"{stats['val_count']} val (ratio: {stats['ratio']:.2f})")
        
        # Save full analysis
        analysis = {
            "train_only_classes": list(train_only),
            "val_only_classes": list(val_only),
            "common_classes": len(common_classes),
            "imbalance_ratios": imbalance_ratios
        }
        
        save_path = Path(save_dir)
        analysis_file = save_path / "class_imbalance_analysis.json"
        with open(analysis_file, 'w') as f:
            json.dump(analysis, f, indent=2)
        
        print(f"\nSaved full analysis to: {analysis_file}")