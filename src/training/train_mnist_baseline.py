"""
MNIST Baseline Training Script
Trains ideal optical network on MNIST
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
import time
import os
import argparse
from datetime import datetime
from sklearn.metrics import confusion_matrix, classification_report

from src.architectures.optical_cnn import OpticalMNISTNet

# Parse arguments
parser = argparse.ArgumentParser()
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--epochs', type=int, default=30)
parser.add_argument('--hidden_dim', type=int, default=64)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--run_name', type=str, default=None)
args = parser.parse_args()

# Configuration
config = {
    'batch_size': args.batch_size,
    'learning_rate': args.lr,
    'epochs': args.epochs,
    'hidden_dim': args.hidden_dim,
    'seed': args.seed,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}

# Set random seeds
torch.manual_seed(config['seed'])
np.random.seed(config['seed'])
if config['device'] == 'cuda':
    torch.cuda.manual_seed(config['seed'])

print("="*60)
print("MNIST BASELINE TRAINING")
print("="*60)
print(f"Configuration: {config}")
print(f"Device: {config['device']}")

# Create results directory
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
if args.run_name:
    run_dir = f"results/phase1/mnist/{args.run_name}"
else:
    run_dir = f"results/phase1/mnist/run_{timestamp}"
os.makedirs(run_dir, exist_ok=True)

# Data loading
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# Download MNIST if not exists
train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST('./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False)

print(f"Training samples: {len(train_dataset)}")
print(f"Test samples: {len(test_dataset)}")

# Model initialization
model = OpticalMNISTNet(hidden_dim=config['hidden_dim']).to(config['device'])
print(f"Total parameters: {model.get_parameter_count()}")

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

# Training loop
train_losses = []
train_accs = []
test_accs = []
best_test_acc = 0.0

print("\nStarting training...")
for epoch in range(config['epochs']):
    # Training phase
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['epochs']}")
    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(config['device']), target.to(config['device'])
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{running_loss/(batch_idx+1):.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    train_loss = running_loss / len(train_loader)
    train_acc = 100. * correct / total
    train_losses.append(train_loss)
    train_accs.append(train_acc)
    
    # Testing phase
    model.eval()
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(config['device']), target.to(config['device'])
            output = model(data)
            _, predicted = output.max(1)
            test_total += target.size(0)
            test_correct += predicted.eq(target).sum().item()
    
    test_acc = 100. * test_correct / test_total
    test_accs.append(test_acc)
    
    # Learning rate scheduling
    scheduler.step(test_acc)
    
    # Save best model
    if test_acc > best_test_acc:
        best_test_acc = test_acc
        torch.save(model.state_dict(), f"{run_dir}/best_model.pt")
        print(f"\n  New best model! Test Acc: {test_acc:.2f}%")
    
    print(f"\nEpoch {epoch+1}: Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%")

print(f"\nTraining complete! Best test accuracy: {best_test_acc:.2f}%")

# Final evaluation
print("\nGenerating final evaluation metrics...")
model.eval()
all_preds = []
all_targets = []

with torch.no_grad():
    for data, target in test_loader:
        data, target = data.to(config['device']), target.to(config['device'])
        output = model(data)
        _, predicted = output.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_targets.extend(target.cpu().numpy())

# Confusion matrix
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

# Classification report
report = classification_report(all_targets, all_preds, output_dict=True)
with open(f"{run_dir}/classification_report.json", 'w') as f:
    json.dump(report, f, indent=2)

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
    'final_test_accuracy': float(100. * (np.array(all_preds) == np.array(all_targets)).mean()),
    'train_losses': [float(x) for x in train_losses],
    'train_accs': [float(x) for x in train_accs],
    'test_accs': [float(x) for x in test_accs],
    'timestamp': datetime.now().isoformat()
}

with open(f"{run_dir}/results.json", 'w') as f:
    json.dump(results, f, indent=2)

# Save summary to main results directory
summary = {
    'run_id': timestamp if not args.run_name else args.run_name,
    'best_accuracy': float(best_test_acc),
    'config': config
}
with open('results/phase1/mnist/Ph1_MNIST_Summary.json', 'w') as f:
    json.dump(summary, f, indent=2)

print("\nResults saved to:", run_dir)
print("="*60)

# Verify target achievement
if best_test_acc > 98.0:
    print("✅ Target achieved: Test accuracy > 98%")
else:
    print(f"⚠️ Target not yet achieved: {best_test_acc:.2f}% < 98% - Continue training or tune hyperparameters")
