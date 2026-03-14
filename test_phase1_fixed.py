"""
Fixed direct test of Phase 1 model
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import glob
import os

# Import the exact Phase 1 model
from src.architectures.optical_cnn import OpticalMNISTNet

def main():
    device = 'cuda'
    print("="*60)
    print("DIRECT PHASE 1 MODEL TEST - FIXED")
    print("="*60)
    
    # Find model
    run_dirs = glob.glob('results/phase1/mnist/run_*')
    latest_run = max(run_dirs, key=os.path.getctime)
    model_path = os.path.join(latest_run, 'best_model.pt')
    
    print(f"Loading model from: {model_path}")
    
    # Load model
    model = OpticalMNISTNet(hidden_dim=64)
    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint)
    model = model.to(device)
    model.eval()
    
    # IMPORTANT: Disable gradients for all parameters
    for param in model.parameters():
        param.requires_grad = False
    
    print("✅ Model loaded successfully (gradients disabled)")
    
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
    with torch.no_grad():  # This ensures no gradients are computed
        for data, target in tqdm(test_loader, desc="Testing"):
            data, target = data.to(device), target.to(device)
            
            # Simple forward pass
            output = model(data)
            
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    
    accuracy = 100. * correct / total
    print(f"\n📊 Accuracy: {accuracy:.2f}%")
    
    # Check if it's correct
    if accuracy > 95:
        print("✅ Phase 1 model working correctly!")
    else:
        print("❌ Phase 1 model NOT working correctly")
        
        # Debug with torch.no_grad()
        print("\nDebugging first batch:")
        data, target = next(iter(test_loader))
        data, target = data.to(device), target.to(device)
        
        with torch.no_grad():
            output = model(data)
            probs = torch.softmax(output, dim=1)
            
            print(f"Target: {target[:10].cpu().numpy()}")
            print(f"Predicted: {output[:10].argmax(1).cpu().numpy()}")
            print(f"Max probability: {probs.max(1)[0][:10].cpu().numpy()}")

if __name__ == "__main__":
    main()
