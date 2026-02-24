#!/usr/bin/env python
"""
Environment Verification Script for Phase 1
Run this to verify PyTorch CUDA setup before proceeding
"""

import torch
import numpy as np
import sys
import time
import json
from datetime import datetime

print("=" * 60)
print("ENVIRONMENT VERIFICATION - PHASE 1")
print("=" * 60)

# Python version
print(f"\n1. Python Version: {sys.version}")

# PyTorch version
print(f"\n2. PyTorch Version: {torch.__version__}")

# CUDA availability
print(f"\n3. CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"   CUDA Version: {torch.version.cuda}")
    print(f"   GPU Count: {torch.cuda.device_count()}")
    print(f"   GPU Name: {torch.cuda.get_device_name(0)}")
    print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
else:
    print("   ERROR: CUDA not available. Check drivers and PyTorch installation.")
    sys.exit(1)

# Create test tensors
print(f"\n4. Tensor Operations Test:")
x_cpu = torch.randn(1000, 1000)
x_gpu = x_cpu.cuda()

print(f"   CPU Tensor: {x_cpu.device}")
print(f"   GPU Tensor: {x_gpu.device}")

# Benchmark
print(f"\n5. Performance Benchmark (1000x1000 matrix multiply):")

# CPU benchmark
start_time = time.time()
for _ in range(10):
    _ = torch.mm(x_cpu, x_cpu)
cpu_time = time.time() - start_time
print(f"   CPU Time (10 runs): {cpu_time:.4f} s")

# GPU benchmark
start_time = time.time()
for _ in range(10):
    _ = torch.mm(x_gpu, x_gpu)
torch.cuda.synchronize()
gpu_time = time.time() - start_time
print(f"   GPU Time (10 runs): {gpu_time:.4f} s")
print(f"   Speedup: {cpu_time/gpu_time:.2f}x")

# Mixed precision test
print(f"\n6. Mixed Precision Test:")
x_fp16 = x_gpu.half()
start_time = time.time()
for _ in range(10):
    _ = torch.mm(x_fp16, x_fp16)
torch.cuda.synchronize()
fp16_time = time.time() - start_time
print(f"   FP16 Time: {fp16_time:.4f} s")
print(f"   FP16 Speedup vs FP32: {gpu_time/fp16_time:.2f}x")

# Memory info
print(f"\n7. GPU Memory Info:")
print(f"   Allocated: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")
print(f"   Cached: {torch.cuda.memory_reserved(0) / 1e9:.2f} GB")

# Save results
results = {
    "timestamp": datetime.now().isoformat(),
    "python_version": sys.version,
    "torch_version": torch.__version__,
    "cuda_version": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "gpu_name": torch.cuda.get_device_name(0),
    "gpu_memory_gb": torch.cuda.get_device_properties(0).total_memory / 1e9,
    "cpu_benchmark_seconds": cpu_time,
    "gpu_benchmark_seconds": gpu_time,
    "speedup": cpu_time/gpu_time,
    "fp16_speedup": gpu_time/fp16_time
}

with open('results/phase1/environment/Ph1_Env_Summary.json', 'w') as f:
    json.dump(results, f, indent=2)

print("\n" + "=" * 60)
print("Environment verification complete!")
print("Results saved to: results/phase1/environment/Ph1_Env_Summary.json")
print("=" * 60)
