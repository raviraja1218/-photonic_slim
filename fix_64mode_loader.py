"""
Fix 64-mode model loading by using original model class
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import sys
import os

# Add path to import original Phase 1 model
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.architectures.optical_cnn import OpticalMNISTNet

def main():
    device = 'cuda'
    print("="*60)
    print("FIXED 64-MODE MODEL LOADING")
    print("="*60)
    
    # Load model using original class
    model_path = 'results/phase1/mnist/run_20260217_195134/best_model.pt'
    print(f"Loading: {model_path}")
    
    model = OpticalMNISTNet(hidden_dim=64).to(device)
    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint)
    model.eval()
    print("✅ Model loaded using original class")
    
    # Load test data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    # Test accuracy
    correct = 0
    total = 0
    
    print("\nTesting model...")
    with torch.no_grad():
        for data, target in tqdm(test_loader, desc="Testing"):
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    
    accuracy = 100. * correct / total
    print(f"\n📊 Accuracy: {accuracy:.2f}%")
    
    if accuracy > 95:
        print("✅ SUCCESS! 64-mode model working correctly!")
    else:
        print("❌ Still not working - architecture mismatch")

if __name__ == "__main__":
    main()
