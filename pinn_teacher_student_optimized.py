"""
Teacher-Student PINN with Knowledge Distillation - OPTIMIZED
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
from tqdm import tqdm

from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline
from src.architectures.clements_mesh import ClementsMesh

# ============================================
# COMPACT TEACHER (still powerful but faster)
# ============================================
class CompactTeacher(nn.Module):
    def __init__(self, n_modes=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_modes, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_modes)
        )
        # Initialize
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                nn.init.zeros_(m.bias)
        
        print(f"✅ CompactTeacher: {sum(p.numel() for p in self.parameters()):,} params")
    
    def forward(self, x):
        return self.net(x)

# ============================================
# STUDENT (stays under 100k)
# ============================================
class Student(nn.Module):
    def __init__(self, n_modes=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_modes, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_modes)
        )
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)
        
        self.scale = nn.Parameter(torch.tensor(0.1))
        print(f"✅ Student: {sum(p.numel() for p in self.parameters()):,} params")
    
    def forward(self, x):
        return x + self.net(x) * self.scale

# ============================================
# Phase 1 Model
# ============================================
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

def train():
    device = 'cuda'
    print("="*60)
    print("TEACHER-STUDENT PINN - OPTIMIZED")
    print("="*60)
    
    # Load Phase 1
    phase1 = Phase1Model().to(device)
    phase1.load_state_dict(torch.load('results/phase1/phase1_98.pt'))
    phase1.eval()
    
    # Data with smaller batch for speed
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST('./data', train=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=4)
    test_loader = DataLoader(datasets.MNIST('./data', train=False, transform=transform), 
                            batch_size=128, shuffle=False, num_workers=4)
    
    thermal = ThermalCrosstalk(64).to(device)
    
    # ============================================
    # Train Teacher (5 epochs only - just to get good baseline)
    # ============================================
    print("\n" + "="*60)
    print("TRAINING TEACHER (5 epochs)")
    print("="*60)
    
    teacher = CompactTeacher(64).to(device)
    optimizer = optim.Adam(teacher.parameters(), lr=0.001)
    
    for epoch in range(5):
        teacher.train()
        total_loss = 0
        
        for data, target in tqdm(train_loader, desc=f"Teacher Epoch {epoch+1}"):
            data, target = data.to(device), target.to(device)
            
            with torch.no_grad():
                phases = phase1.downsample(data.view(data.size(0), -1))
            
            correction = teacher(phases)
            corrected = phases + correction * 0.1
            
            corrected_complex = corrected.to(torch.complex64)
            mesh_out = phase1.optical_mesh(corrected_complex)
            intensity = torch.abs(mesh_out)**2
            output = phase1.classifier(intensity)
            
            loss = nn.CrossEntropyLoss()(output, target)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        print(f"Epoch {epoch+1}: Loss={total_loss/len(train_loader):.4f}")
    
    torch.save(teacher.state_dict(), 'results/phase2/pinn/teacher_compact.pt')
    teacher.eval()
    
    # ============================================
    # Train Student with Distillation
    # ============================================
    print("\n" + "="*60)
    print("TRAINING STUDENT WITH DISTILLATION")
    print("="*60)
    
    student = Student(64).to(device)
    
    # Single stage training with all noise from start
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    optimizer = optim.Adam(student.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
    
    best_acc = 0
    
    for epoch in range(30):
        student.train()
        total_loss = 0
        
        for data, target in tqdm(train_loader, desc=f"Student Epoch {epoch+1}"):
            data, target = data.to(device), target.to(device)
            
            with torch.no_grad():
                phases = phase1.downsample(data.view(data.size(0), -1))
                teacher_correction = teacher(phases)
                teacher_phases = phases + teacher_correction * 0.1
            
            # Student with noise
            student_correction = student(phases)
            student_phases = phases + student_correction
            noisy_student = noise(student_phases)
            
            # Forward through mesh
            student_complex = noisy_student.to(torch.complex64)
            mesh_out = phase1.optical_mesh(student_complex)
            intensity = torch.abs(mesh_out)**2
            student_output = phase1.classifier(intensity)
            
            # Losses
            loss_cls = nn.CrossEntropyLoss()(student_output, target)
            loss_distill = nn.MSELoss()(student_phases, teacher_phases)
            
            loss = loss_cls + 1.0 * loss_distill
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        scheduler.step()
        
        # Validation
        student.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                phases = phase1.downsample(data.view(data.size(0), -1))
                student_correction = student(phases)
                student_phases = phases + student_correction
                noisy_student = noise(student_phases)
                
                student_complex = noisy_student.to(torch.complex64)
                mesh_out = phase1.optical_mesh(student_complex)
                intensity = torch.abs(mesh_out)**2
                output = phase1.classifier(intensity)
                
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        acc = 100. * correct / total
        print(f"Epoch {epoch+1}: Val={acc:.2f}%, Loss={total_loss/len(train_loader):.4f}")
        
        if acc > best_acc:
            best_acc = acc
            torch.save(student.state_dict(), 'results/phase2/pinn/student_best.pt')
        
        if acc > 95:
            print(f"\n🎉 TARGET ACHIEVED at epoch {epoch+1}!")
            break
    
    print(f"\n{'='*60}")
    print(f"FINAL RESULT: {best_acc:.2f}%")
    print(f"{'='*60}")

if __name__ == "__main__":
    train()
