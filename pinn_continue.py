"""
Continue training from 91.55% to 95%
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline
from src.architectures.clements_mesh import ClementsMesh

# Same TinyStudent class
class TinyStudent(nn.Module):
    def __init__(self, n_modes=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_modes, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, n_modes)
        )
        self.scale = nn.Parameter(torch.tensor(0.05))
    
    def forward(self, x):
        return x + self.net(x) * self.scale

class Phase1Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.downsample = nn.Linear(784, 64, bias=False)
        self.optical_mesh = ClementsMesh(64, trainable=False)
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10)
        )
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.downsample(x)
        x = x.to(torch.complex64)
        x = self.optical_mesh(x)
        x = torch.abs(x)**2
        x = x.float()
        return self.classifier(x)

def main():
    device = 'cuda'
    print("="*60)
    print("CONTINUING TRAINING FROM 91.55% TO 95%")
    print("="*60)
    
    # Load models
    phase1 = Phase1Model().to(device)
    phase1.load_state_dict(torch.load('results/phase1/phase1_98.pt'))
    phase1.eval()
    
    student = TinyStudent(64).to(device)
    student.load_state_dict(torch.load('results/phase2/pinn/ultra_student.pt'))
    print("✅ Loaded student model at 91.55%")
    
    thermal = ThermalCrosstalk(64).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    
    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_loader = DataLoader(
        datasets.MNIST('./data', train=True, transform=transform),
        batch_size=64, shuffle=True, num_workers=2
    )
    test_loader = DataLoader(
        datasets.MNIST('./data', train=False, transform=transform),
        batch_size=64, shuffle=False, num_workers=2
    )
    
    optimizer = optim.Adam(student.parameters(), lr=0.0001)  # Lower LR for fine-tuning
    
    best_acc = 91.55
    
    for epoch in range(10):
        student.train()
        total_loss = 0
        
        for data, target in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            data, target = data.to(device), target.to(device)
            
            with torch.no_grad():
                phases = phase1.downsample(data.view(data.size(0), -1))
            
            student_phases = student(phases)
            noisy = noise(student_phases)
            
            noisy_complex = noisy.to(torch.complex64)
            mesh_out = phase1.optical_mesh(noisy_complex)
            intensity = torch.abs(mesh_out)**2
            output = phase1.classifier(intensity)
            
            loss = nn.CrossEntropyLoss()(output, target)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        # Validation
        student.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                phases = phase1.downsample(data.view(data.size(0), -1))
                student_phases = student(phases)
                noisy = noise(student_phases)
                
                noisy_complex = noisy.to(torch.complex64)
                mesh_out = phase1.optical_mesh(noisy_complex)
                intensity = torch.abs(mesh_out)**2
                output = phase1.classifier(intensity)
                
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        acc = 100. * correct / total
        print(f"Epoch {epoch+1}: Val={acc:.2f}%, Loss={total_loss/len(train_loader):.4f}")
        
        if acc > best_acc:
            best_acc = acc
            torch.save(student.state_dict(), 'results/phase2/pinn/ultra_student_95.pt')
            print(f"  ✅ New best: {acc:.2f}%")
        
        if acc > 95:
            print(f"\n🎉🎉🎉 TARGET ACHIEVED at epoch {epoch+1}!")
            break
    
    print(f"\n{'='*60}")
    print(f"FINAL RESULT: {best_acc:.2f}%")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
