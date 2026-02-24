"""
Calculate energy efficiency in fJ/MAC
"""

import torch
import numpy as np
import pandas as pd
import time

from src.architectures.slim_working import WorkingSLiM

def count_mac(batch_size=64, virtual_depth=100, resolution=32*32):
    """Count MAC operations per inference"""
    # Encoder: 784 * 512 + 512 * 1024
    encoder_mac = (784 * 512) + (512 * 1024)
    
    # Per layer: complex multiplication = 4 real MACs per pixel
    per_layer_mac = resolution * 4 * 2  # 2 wavelengths
    
    # Classifier
    classifier_mac = (resolution * 256) + (256 * 128) + (128 * 10)
    
    total_mac = encoder_mac + (virtual_depth * per_layer_mac) + classifier_mac
    return total_mac

def measure_inference_time(model, batch_size=64, num_runs=100):
    """Measure average inference time per image in ms"""
    device = 'cuda'
    x = torch.randn(batch_size, 1, 28, 28).to(device)
    
    # Warmup
    for _ in range(10):
        _ = model(x)
    
    # Measure
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(num_runs):
        _ = model(x)
    torch.cuda.synchronize()
    end = time.time()
    
    total_time = (end - start) * 1000  # ms
    per_image_time = total_time / (num_runs * batch_size)
    
    return per_image_time

def calculate_energy_efficiency():
    """Calculate fJ/MAC based on laser power assumptions"""
    print("="*60)
    print("ENERGY EFFICIENCY BENCHMARKING")
    print("="*60)
    
    device = 'cuda'
    model = WorkingSLiM(virtual_depth=100).to(device)
    
    # Count MACs
    total_mac = count_mac(virtual_depth=100)
    print(f"\nMAC operations per inference: {total_mac:,}")
    
    # Measure inference time
    inference_time_ms = measure_inference_time(model)
    print(f"Inference time per image: {inference_time_ms:.3f} ms")
    
    # Laser power assumptions (typical values)
    laser_power_mw = 10  # 10 mW laser
    wall_plug_efficiency = 0.3  # 30% electrical to optical
    
    # Calculate energy
    time_per_image_s = inference_time_ms / 1000
    energy_per_image_j = (laser_power_mw / 1000) * time_per_image_s / wall_plug_efficiency
    energy_per_image_fj = energy_per_image_j * 1e15  # Convert to femtojoules
    
    energy_per_mac_fj = energy_per_image_fj / total_mac
    
    print(f"\nEnergy Calculations:")
    print(f"  Laser power: {laser_power_mw} mW")
    print(f"  Time per image: {time_per_image_s*1000:.2f} ms")
    print(f"  Energy per image: {energy_per_image_fj:.2f} fJ")
    print(f"  Energy per MAC: {energy_per_mac_fj:.2f} fJ/MAC")
    print(f"  Target < 100 fJ/MAC: {'✅ PASS' if energy_per_mac_fj < 100 else '❌ FAIL'}")
    
    # Save results
    results = {
        'total_mac': total_mac,
        'inference_time_ms': inference_time_ms,
        'energy_per_image_fj': energy_per_image_fj,
        'energy_per_mac_fj': energy_per_mac_fj,
        'below_100_fj': energy_per_mac_fj < 100
    }
    
    df = pd.DataFrame([results])
    df.to_csv('results/phase3_slim/Ph3_Energy_Profile.csv', index=False)
    print("\n✅ Saved: results/phase3_slim/Ph3_Energy_Profile.json")

if __name__ == "__main__":
    calculate_energy_efficiency()
