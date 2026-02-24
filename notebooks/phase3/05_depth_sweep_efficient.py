import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from src.architectures.slim_recurrent_efficient import RecurrentSLiMEfficient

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
        correct = sum((model(data.to(device)).argmax(1) == target.to(device)).sum().item() 
                      for data, target in test_loader)
        acc = 100. * correct / len(test_loader.dataset)
        best_acc = max(best_acc, acc)
        print(f"Depth {depth}, Epoch {epoch+1}: Acc={acc:.2f}%")
    
    return best_acc

depths = [1, 10, 20, 30, 40, 50, 75, 100]
results = []

for d in depths:
    acc = evaluate_depth(d)
    results.append({'depth': d, 'accuracy': acc})
    pd.DataFrame(results).to_csv('results/phase3_slim/Ph3_Depth_vs_Accuracy.csv', index=False)

plt.plot([r['depth'] for r in results], [r['accuracy'] for r in results], 'bo-')
plt.xlabel('Virtual Depth')
plt.ylabel('Accuracy (%)')
plt.title('SLiM Depth Scaling')
plt.grid(True)
plt.savefig('figures/phase3/Ph3_Depth_Scaling.png')
print("✅ Done!")
