"""
Teacher-Student PINN with Knowledge Distillation
Teacher = Ideal model (no noise)
Student = PINN that learns to match teacher's internal representations
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F

from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline
from src.architectures.clements_mesh import ClementsMesh

# ============================================
# TEACHER MODEL (Ideal - no noise)
# ============================================
class TeacherPINN(nn.Module):
    """Teacher model that sees no noise - knows the correct phases"""
    def __init__(self, n_modes=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_modes, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_modes)
        )
        # Initialize to identity
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                nn.init.zeros_(m.bias)
        
        print(f"✅ TeacherPINN: {sum(p.numel() for p in self.parameters()):,} params")
    
    def forward(self, x):
        return self.net(x)

# ============================================
# STUDENT PINN (Learns from teacher)
# ============================================
class StudentPINN(nn.Module):
    def __init__(self, n_modes=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_modes, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_modes)
        )
        # Initialize to small values
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)
        
        self.scale = nn.Parameter(torch.tensor(0.1))
        print(f"✅ StudentPINN: {sum(p.numel() for p in self.parameters()):,} params")
    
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
    
    def forward(self, x, phases=None):
        if phases is None:
            x = x.view(x.size(0), -1)
            x = self.downsample(x)
        else:
            x = phases
        x = x.to(torch.complex64)
        x = self.optical_mesh(x)
        x = torch.abs(x)**2
        x = x.float()
        return self.classifier(x)

# ============================================
# Training with Knowledge Distillation
# ============================================
def train_teacher(phase1, train_loader, device):
    """Train teacher model on ideal (no noise) data"""
    print("\n" + "="*60)
    print("TRAINING TEACHER MODEL (Ideal)")
    print("="*60)
    
    teacher = TeacherPINN(64).to(device)
    optimizer = optim.AdamW(teacher.parameters(), lr=0.001)
    
    best_loss = float('inf')
    
    for epoch in range(20):
        teacher.train()
        total_loss = 0
        
        for data, target in tqdm(train_loader, desc=f"Teacher Epoch {epoch+1}"):
            data, target = data.to(device), target.to(device)
            
            with torch.no_grad():
                phases = phase1.downsample(data.view(data.size(0), -1))
            
            # Teacher predicts correction
            correction = teacher(phases)
            corrected = phases + correction * 0.1
            
            # Forward through mesh
            corrected_complex = corrected.to(torch.complex64)
            mesh_out = phase1.optical_mesh(corrected_complex)
            intensity = torch.abs(mesh_out)**2
            output = phase1.classifier(intensity)
            
            # Teacher loss (classification + phase preservation)
            loss_cls = nn.CrossEntropyLoss()(output, target)
            loss_phase = nn.MSELoss()(corrected, phases)
            
            loss = loss_cls + 0.1 * loss_phase
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(teacher.state_dict(), 'results/phase2/pinn/teacher.pt')
    
    return teacher

def train_student_with_distillation(teacher, phase1, train_loader, test_loader, device):
    """Train student to mimic teacher while handling noise"""
    print("\n" + "="*60)
    print("TRAINING STUDENT WITH KNOWLEDGE DISTILLATION")
    print("="*60)
    
    student = StudentPINN(64).to(device)
    thermal = ThermalCrosstalk(64).to(device)
    
    # Progressive stages
    stages = [
        {"noise": 0.01, "bits": 8, "temp": 4.0, "epochs": 5},
        {"noise": 0.02, "bits": 7, "temp": 3.0, "epochs": 5},
        {"noise": 0.03, "bits": 6, "temp": 2.0, "epochs": 5},
        {"noise": 0.04, "bits": 5, "temp": 1.0, "epochs": 5},
        {"noise": 0.05, "bits": 4, "temp": 0.5, "epochs": 10},
    ]
    
    best_acc = 0
    teacher.eval()
    
    for stage_idx, stage in enumerate(stages):
        print(f"\n{'='*60}")
        print(f"STAGE {stage_idx+1}: noise={stage['noise']}, bits={stage['bits']}")
        print(f"{'='*60}")
        
        noise = NoisePipeline(thermal, n_bits=stage['bits'], noise_std=stage['noise']).to(device)
        optimizer = optim.AdamW(student.parameters(), lr=0.0005)
        
        for epoch in range(stage['epochs']):
            # Training
            student.train()
            total_loss = 0
            
            for data, target in tqdm(train_loader, desc=f"Stage {stage_idx+1} Epoch {epoch+1}"):
                data, target = data.to(device), target.to(device)
                
                with torch.no_grad():
                    phases = phase1.downsample(data.view(data.size(0), -1))
                    
                    # Teacher's ideal correction (no noise)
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
                
                # Classification loss
                loss_cls = nn.CrossEntropyLoss()(student_output, target)
                
                # Knowledge distillation loss (match teacher's phase corrections)
                loss_distill = nn.MSELoss()(student_phases, teacher_phases)
                
                # Feature matching loss (match internal representations)
                with torch.no_grad():
                    teacher_features = teacher.net[:4](phases)
                student_features = student.net[:4](phases)
                loss_feature = nn.MSELoss()(student_features, teacher_features)
                
                # Combined loss
                loss = loss_cls + 10.0 * loss_distill + 1.0 * loss_feature
                
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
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
                print(f"\n🎉 TARGET ACHIEVED at stage {stage_idx+1}, epoch {epoch+1}!")
                return student, best_acc
    
    return student, best_acc

def main():
    device = 'cuda'
    print("="*60)
    print("TEACHER-STUDENT PINN WITH KNOWLEDGE DISTILLATION")
    print("="*60)
    
    # Load Phase 1
    phase1 = Phase1Model().to(device)
    phase1.load_state_dict(torch.load('results/phase1/phase1_98.pt'))
    phase1.eval()
    
    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST('./data', train=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, num_workers=4)
    test_loader = DataLoader(datasets.MNIST('./data', train=False, transform=transform), 
                            batch_size=256, shuffle=False, num_workers=4)
    
    # Step 1: Train teacher on ideal data
    teacher = train_teacher(phase1, train_loader, device)
    
    # Step 2: Train student with knowledge distillation
    student, best_acc = train_student_with_distillation(teacher, phase1, train_loader, test_loader, device)
    
    print(f"\n{'='*60}")
    print(f"FINAL RESULT: {best_acc:.2f}%")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
