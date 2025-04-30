import os
import gc
import torch
import psutil
import functools
from typing import Dict, Any, Optional, Callable
from contextlib import contextmanager

class MemoryTracker:
    """
    Utility for tracking memory usage during model training.
    Tracks both GPU and CPU memory with labeled checkpoints.
    """
    def __init__(self, log_func=print, enabled=True, log_frequency=1):
        self.log_func = log_func
        self.enabled = enabled
        self.log_frequency = log_frequency
        self.counter = 0
        self.checkpoints = {}
        self.baseline_gpu = self._get_gpu_memory_usage()
        self.baseline_cpu = self._get_cpu_memory_usage()
        
    def _get_gpu_memory_usage(self) -> Dict[str, Any]:
        """Get current GPU memory usage."""
        if not torch.cuda.is_available():
            return {"allocated": 0, "reserved": 0}
        
        return {
            "allocated": torch.cuda.memory_allocated() / (1024**2),  # MB
            "reserved": torch.cuda.memory_reserved() / (1024**2)     # MB
        }
    
    def _get_cpu_memory_usage(self) -> Dict[str, Any]:
        """Get current CPU memory usage."""
        process = psutil.Process(os.getpid())
        return {
            "rss": process.memory_info().rss / (1024**2),  # MB
            "percent": process.memory_percent()
        }
    
    def checkpoint(self, name: str, force_log: bool = False) -> None:
        """Record memory usage at this checkpoint."""
        if not self.enabled:
            return
            
        self.counter += 1
        if not force_log and (self.counter % self.log_frequency != 0):
            return
            
        gpu_mem = self._get_gpu_memory_usage()
        cpu_mem = self._get_cpu_memory_usage()
        
        gpu_diff = {k: gpu_mem[k] - self.baseline_gpu[k] for k in gpu_mem}
        cpu_diff = {k: cpu_mem[k] - self.baseline_cpu[k] for k in cpu_mem}
        
        checkpoint_data = {
            "gpu": gpu_mem,
            "gpu_diff": gpu_diff,
            "cpu": cpu_mem,
            "cpu_diff": cpu_diff
        }
        
        self.checkpoints[name] = checkpoint_data
        
        # Log the checkpoint
        self.log_func(f"MEMORY [{name}] "
                     f"GPU: {gpu_mem['allocated']:.1f}MB alloc, {gpu_mem['reserved']:.1f}MB reserved "
                     f"(+{gpu_diff['allocated']:.1f}MB, +{gpu_diff['reserved']:.1f}MB) | "
                     f"CPU: {cpu_mem['rss']:.1f}MB, {cpu_mem['percent']:.1f}%")
    
    def reset_baseline(self) -> None:
        """Reset the baseline memory usage values."""
        self.baseline_gpu = self._get_gpu_memory_usage()
        self.baseline_cpu = self._get_cpu_memory_usage()
    
    @contextmanager
    def track(self, name: str, force_log: bool = True):
        """Context manager to track memory before and after a block of code."""
        if not self.enabled:
            yield
            return
            
        # Force garbage collection before measurement for more accurate results
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        self.checkpoint(f"{name}_start", force_log)
        try:
            yield
        finally:
            # Force garbage collection after the block completes
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.checkpoint(f"{name}_end", force_log)
    
    def summary(self) -> None:
        """Print a summary of all memory checkpoints."""
        if not self.enabled or not self.checkpoints:
            return
            
        self.log_func("\n===== MEMORY TRACKING SUMMARY =====")
        for name, data in self.checkpoints.items():
            gpu_mem = data["gpu"]
            gpu_diff = data["gpu_diff"]
            cpu_mem = data["cpu"]
            cpu_diff = data["cpu_diff"]
            
            self.log_func(f"[{name}] "
                         f"GPU: {gpu_mem['allocated']:.1f}MB alloc, {gpu_mem['reserved']:.1f}MB reserved "
                         f"(+{gpu_diff['allocated']:.1f}MB, +{gpu_diff['reserved']:.1f}MB) | "
                         f"CPU: {cpu_mem['rss']:.1f}MB, {cpu_mem['percent']:.1f}%")
        self.log_func("=====================================")

def memory_tracked(func=None, *, name=None):
    """Decorator to track memory usage for a function."""
    def decorator(f):
        @functools.wraps(f)
        def wrapper(*args, **kwargs):
            # Get function name if name not provided
            func_name = name if name is not None else f.__name__
            
            # Get the memory tracker instance - assumes it's a global variable or passed in kwargs
            tracker = kwargs.pop('memory_tracker', None)
            if tracker is None:
                # Try to get from global scope
                import inspect
                frame = inspect.currentframe().f_back
                while frame:
                    if 'memory_tracker' in frame.f_locals:
                        tracker = frame.f_locals['memory_tracker']
                        break
                    frame = frame.f_back
            
            if tracker is None or not hasattr(tracker, 'track'):
                # No tracker found, just run the function
                return f(*args, **kwargs)
                
            with tracker.track(func_name):
                return f(*args, **kwargs)
        return wrapper
    
    if func is None:
        return decorator
    return decorator(func)