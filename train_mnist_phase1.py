"""
MNIST Training - Phase 1 Final
Using working Clements mesh
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json
import os
from datetime import datetime
from sklearn.metrics import confusion_matrix, classification_report

from src.architectures.clements_mesh import ClementsMesh

class OpticalMNISTNet(nn.Module):
    """Optical neural network for MNIST using Clements mesh"""
    
    def __init__(self, input_dim=784, hidden_dim=64, num_classes=10):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # Downsample to mesh size
        self.downsample = nn.Linear(input_dim, hidden_dim, bias=False)
        
        # Optical mesh (unitary transformation)
        self.optical_mesh = ClementsMesh(hidden_dim, trainable=True)
        
        # Electronic classifier
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        # Flatten image
        x = x.view(x.size(0), -1)
        
        # Downsample to hidden_dim
        x = self.downsample(x)
        
        # Convert to complex for optical processing
        x_complex = x.to(torch.complex64)
        
        # Optical transformation
        x_optical = self.optical_mesh(x_complex)
        
        # Detection: intensity (|·|²)
        x_intensity = torch.abs(x_optical)**2
        
        # Convert back to real for electronics
        x_real = x_intensity.float()
        
        # Classification
        x_out = self.classifier(x_real)
        
        return x_out
    
    def get_parameter_count(self):
        optical_params = self.optical_mesh.get_parameter_count()
        electronic_params = sum(p.numel() for p in self.classifier.parameters())
        downsample_params = sum(p.numel() for p in self.downsample.parameters())
        return optical_params + electronic_params + downsample_params

def train_epoch(model, loader, optimizer, criterion, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc="Training")
    for data, target in pbar:
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
        
        pbar.set_postfix({
            'loss': f'{running_loss/(pbar.n+1):.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    return running_loss / len(loader), 100. * correct / total

def evaluate(model, loader, device):
    """Evaluate on test set"""
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
    
    return 100. * correct / total, all_preds, all_targets

def main():
    # Configuration
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config = {
        'batch_size': 64,
        'learning_rate': 0.001,
        'epochs': 20,
        'hidden_dim': 64,
        'seed': 42,
        'device': device
    }
    
    print("="*60)
    print("MNIST BASELINE TRAINING - PHASE 1")
    print("="*60)
    print(f"Config: {config}")
    
    # Set random seed
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    
    # Create run directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = f"results/phase1/mnist/run_{timestamp}"
    os.makedirs(run_dir, exist_ok=True)
    
    # Data loading
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, download=True, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # Model
    model = OpticalMNISTNet(hidden_dim=config['hidden_dim']).to(device)
    print(f"Total parameters: {model.get_parameter_count()}")
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)
    
    # Training loop
    train_losses = []
    train_accs = []
    test_accs = []
    best_test_acc = 0.0
    
    for epoch in range(config['epochs']):
        print(f"\nEpoch {epoch+1}/{config['epochs']}")
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        # Evaluate
        test_acc, _, _ = evaluate(model, test_loader, device)
        test_accs.append(test_acc)
        
        # Scheduler
        scheduler.step(test_acc)
        
        # Save best model
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save(model.state_dict(), f"{run_dir}/best_model.pt")
            print(f"  New best model! Test Acc: {test_acc:.2f}%")
        
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%")
    
    # Final evaluation
    print(f"\nBest test accuracy: {best_test_acc:.2f}%")
    
    # Generate confusion matrix
    test_acc, all_preds, all_targets = evaluate(model, test_loader, device)
    cm = confusion_matrix(all_targets, all_preds)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(f"{run_dir}/confusion_matrix.png", dpi=300)
    plt.savefig(f"{run_dir}/confusion_matrix.pdf")
    plt.close()
    
    # Learning curves
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, 'b-', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(train_accs, 'b-', linewidth=2, label='Train')
    plt.plot(test_accs, 'r--', linewidth=2, label='Test')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{run_dir}/learning_curves.png", dpi=300)
    plt.savefig(f"{run_dir}/learning_curves.pdf")
    plt.close()
    
    # Save results
    results = {
        'config': config,
        'best_test_accuracy': float(best_test_acc),
        'final_test_accuracy': float(test_acc),
        'train_losses': [float(x) for x in train_losses],
        'train_accs': [float(x) for x in train_accs],
        'test_accs': [float(x) for x in test_accs],
        'timestamp': datetime.now().isoformat()
    }
    
    with open(f"{run_dir}/results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save summary
    summary = {
        'run_id': timestamp,
        'best_accuracy': float(best_test_acc),
        'config': config
    }
    with open('results/phase1/mnist/Ph1_MNIST_Summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("\n" + "="*60)
    if best_test_acc > 98.0:
        print(f"✅ TARGET ACHIEVED: {best_test_acc:.2f}% > 98%")
    else:
        print(f"⚠️ Current accuracy: {best_test_acc:.2f}% (target 98%)")
    print("="*60)

if __name__ == "__main__":
    main()
