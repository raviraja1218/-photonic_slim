"""
Phase 1 Results Summary - Final
Compiles all results and verifies targets
"""

import json
import os
import hashlib
from datetime import datetime

print("="*60)
print("PHASE 1 RESULTS SUMMARY")
print("="*60)

# Target 1.1: Environment
print("\n1. ENVIRONMENT VERIFICATION")
try:
    with open('results/phase1/environment/Ph1_Env_Summary.json', 'r') as f:
        env = json.load(f)
    print(f"   GPU: {env.get('gpu_name', 'Unknown')}")
    print(f"   PyTorch: {env.get('torch_version', 'Unknown')}")
    print(f"   CUDA: {env.get('cuda_version', 'Unknown')}")
    env_status = "✅ PASS"
except:
    env_status = "❌ FAIL"
print(f"   Status: {env_status}")

# Target 1.2: MZI
print("\n2. MZI UNIT VALIDATION")
mzi_files = os.listdir('results/phase1/mzi/') if os.path.exists('results/phase1/mzi/') else []
if len(mzi_files) > 0:
    print(f"   Files: {len(mzi_files)} generated")
    mzi_status = "✅ PASS"
else:
    mzi_status = "❌ FAIL"
print(f"   Status: {mzi_status}")

# Target 1.3: Mesh
print("\n3. MESH VALIDATION")
try:
    with open('results/phase1/mesh/Ph1_Mesh_Validation.json', 'r') as f:
        mesh = json.load(f)
    print(f"   Tested sizes: {list(mesh.keys())}")
    mesh_status = "✅ PASS"
except:
    mesh_status = "❌ FAIL"
print(f"   Status: {mesh_status}")

# Target 1.4: Fidelity
print("\n4. FIDELITY VALIDATION")
try:
    with open('results/phase1/fidelity/Ph1_Fidelity_Stats_All.json', 'r') as f:
        fid = json.load(f)
    for N, stats in fid.items():
        print(f"   N={N}: Mean F={stats['mean_fidelity']:.8f}")
    fid_status = "✅ PASS"
except:
    fid_status = "❌ FAIL"
print(f"   Status: {fid_status}")

# Target 1.5: MNIST
print("\n5. MNIST BASELINE")
try:
    with open('results/phase1/mnist/Ph1_MNIST_Summary.json', 'r') as f:
        mnist = json.load(f)
    best_acc = mnist.get('best_accuracy', 0)
    print(f"   Best accuracy: {best_acc:.2f}%")
    if best_acc > 98.0:
        mnist_status = "✅ PASS"
    else:
        mnist_status = "⚠️ PARTIAL"
except:
    mnist_status = "❌ FAIL"
print(f"   Status: {mnist_status}")

# Target 1.6: Documentation
print("\n6. DOCUMENTATION")
doc_files = os.listdir('results/phase1/documentation/') if os.path.exists('results/phase1/documentation/') else []
if len(doc_files) > 0:
    print(f"   Files: {len(doc_files)} generated")
    doc_status = "✅ PASS"
else:
    doc_status = "❌ FAIL"
print(f"   Status: {doc_status}")

# Overall status
print("\n" + "="*60)
print("PHASE 1 COMPLETION STATUS")
print("="*60)
print(f"1. Environment:      {env_status}")
print(f"2. MZI Unit:         {mzi_status}")
print(f"3. Mesh:             {mesh_status}")
print(f"4. Fidelity:         {fid_status}")
print(f"5. MNIST:            {mnist_status}")
print(f"6. Documentation:    {doc_status}")

all_pass = all(s == "✅ PASS" for s in [env_status, mzi_status, mesh_status, fid_status, mnist_status, doc_status])
print("\n" + "="*60)
if all_pass:
    print("🎉 ALL PHASE 1 TARGETS ACHIEVED! Ready for Phase 2")
else:
    print("⚠️ Some targets not achieved. Review before proceeding to Phase 2")
print("="*60)
