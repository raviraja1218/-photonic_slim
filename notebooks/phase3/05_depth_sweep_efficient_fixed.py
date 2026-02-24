import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from src.architectures.slim_recurrent_efficient_fixed import RecurrentSLiMEfficient

def evaluate_depth(depth, epochs=10):
    device = 'cuda'
    model = RecurrentSLiMEfficient(virtual_depth=depth).to(device)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_loader = DataLoader(
        datasets.MNIST('./data', train=True, transform=transform),
        batch_size=64, shuffle=True
    )
    test_loader = DataLoader(
        datasets.MNIST('./data', train=False, transform=transform),
        batch_size=64
    )
    
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    best_acc = 0
    
    for epoch in range(epochs):
        model.train()
        for data, target in tqdm(train_loader, desc=f"Depth {depth} Epoch {epoch+1}"):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            loss = criterion(model(data), target)
            loss.backward()
            optimizer.step()
        
        # Test
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        acc = 100. * correct / total
        best_acc = max(best_acc, acc)
        print(f"Depth {depth}, Epoch {epoch+1}: Acc={acc:.2f}%")
    
    return best_acc

def main():
    print("="*60)
    print("DEPTH VS ACCURACY SWEEP - EFFICIENT")
    print("="*60)
    
    depths = [1, 10, 20, 30, 40, 50, 75, 100]
    results = []
    
    for d in depths:
        print(f"\n--- Testing Depth = {d} layers ---")
        acc = evaluate_depth(d, epochs=10)
        results.append({'depth': d, 'accuracy': acc})
        
        # Save after each depth
        df = pd.DataFrame(results)
        df.to_csv('results/phase3_slim/Ph3_Depth_vs_Accuracy.csv', index=False)
        print(f"Depth {d}: Accuracy = {acc:.2f}%")
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot([r['depth'] for r in results], [r['accuracy'] for r in results], 'bo-', linewidth=2, markersize=8)
    plt.xlabel('Virtual Depth (layers)')
    plt.ylabel('Accuracy (%)')
    plt.title('SLiM: Depth Scaling with Decoupling Masks')
    plt.grid(True, alpha=0.3)
    plt.axhline(y=90, color='r', linestyle='--', label='Target 90%')
    plt.legend()
    plt.tight_layout()
    plt.savefig('figures/phase3/Ph3_Depth_Scaling.png', dpi=300)
    print("\n✅ Saved: figures/phase3/Ph3_Depth_Scaling.png")
    print("✅ Saved: results/phase3_slim/Ph3_Depth_vs_Accuracy.csv")

if __name__ == "__main__":
    main()
