import torch
import pandas as pd
from src.architectures.slim_working import WorkingSLiM

def count_mac():
    # Encoder: 784 * 512 + 512 * 1024 = 401,408 + 524,288 = 925,696
    # Per layer (100 layers): 32*32 * 4 * 2 * 100 = 819,200
    # Classifier: 1024*256 + 256*128 + 128*10 = 262,144 + 32,768 + 1,280 = 296,192
    total = 925696 + 819200 + 296192
    return total

def measure_time():
    device = 'cuda'
    model = WorkingSLiM(virtual_depth=100).to(device)
    x = torch.randn(1, 1, 28, 28).to(device)
    
    # Warmup
    for _ in range(100):
        _ = model(x)
    
    # Measure
    torch.cuda.synchronize()
    import time
    start = time.time()
    for _ in range(1000):
        _ = model(x)
    torch.cuda.synchronize()
    end = time.time()
    
    return (end - start) * 1000 / 1000  # ms per image

macs = count_mac()
time_ms = measure_time()
energy_pj = 10 * time_ms / 1000  # 10mW laser * time in seconds
energy_fj = energy_pj * 1000
energy_per_mac = energy_fj / macs

print(f"MACs: {macs:,}")
print(f"Time: {time_ms:.3f} ms")
print(f"Energy per MAC: {energy_per_mac:.2f} fJ")
print(f"Target <100 fJ/MAC: {'✅ PASS' if energy_per_mac < 100 else '❌ FAIL'}")
