# Photonic SLiM: Physics-Informed Deep Photonic Computing

A hardware–software co-designed framework for **deep optical neural networks** using **physics-informed calibration** and **single-layer recurrent photonic architectures**.

This repository contains the complete implementation used in the paper:

**Single-Layer Integrated Metasurfaces for Deep Photonic Computing via Physics-Informed Teacher-Student Distillation**

---

# Overview

Photonic integrated circuits (PICs) promise **orders-of-magnitude improvements in energy efficiency** for AI workloads by performing matrix–vector multiplications in the optical domain.

However, practical photonic neural networks suffer from the **analog gap** caused by:

* thermal crosstalk
* phase noise
* limited DAC precision
* cascading optical errors

This project introduces two key innovations:

### 1. Physics-Informed Calibration

A **5,249-parameter Physics-Informed Neural Network (PINN)** trained via teacher-student distillation that learns thermal coupling dynamics and pre-compensates heater voltages.

Results:

* Extinction Ratio recovery: **15.53 dB → 63.96 dB**
* Accuracy recovery: **41.73% → 95.27%**

---

### 2. SLiM Architecture

The **Single-Layer Integrated Metasurface (SLiM)** architecture replaces spatial stacking with **temporal recurrence**.

This enables:

* **100-layer virtual depth**
* **95.20% MNIST accuracy**
* **100× fewer physical components**

Key features:

* recurrent optical propagation
* randomized decoupling masks
* dual-wavelength differential detection

---

# Key Results

| Metric                  | Value           |
| ----------------------- | --------------- |
| Baseline Accuracy       | 98.38%          |
| Noisy Hardware Accuracy | 41.73%          |
| PINN-Recovered Accuracy | **95.27%**      |
| SLiM 100-Layer Accuracy | **95.20%**      |
| Extinction Ratio        | **63.96 dB**    |
| Energy Efficiency       | **16.2 fJ/MAC** |
| VRAM for 100 layers     | **0.27 GB**     |

---

# Repository Structure

```
photonic_slim/

src/
 ├── architectures/
 │   ├── mzi_block.py
 │   ├── clements_mesh.py
 │   ├── optical_cnn.py
 │   └── slim_working.py

 ├── physics/
 │   ├── thermal_crosstalk.py
 │   ├── noise_models.py
 │   └── dispersion_models.py

 ├── pinn/
 │   ├── proper_pinn.py
 │   └── loss_functions.py

 └── training/
     ├── train_mnist_baseline.py
     └── train_slim_working.py


notebooks/
 ├── phase1/
 ├── phase2/
 └── phase3/

results/
 ├── phase1/
 ├── phase2/
 └── phase3_slim/

figures/
 ├── phase1/
 ├── phase2/
 └── phase3/

paper/
 ├── figures/
 └── supplementary/
```

---

# Installation

Clone the repository

```bash
git clone https://github.com/raviraja1218/-photonic_slim.git
cd -photonic_slim
```

Create the environment

```bash
conda env create -f environment.yml
conda activate photonic_slim
```

Install additional dependencies

```bash
pip install -r requirements.txt
```

---

# Running Experiments

### Phase 1 — Photonic Mesh Baseline

```bash
python src/training/train_mnist_baseline.py
```

This trains the baseline **Clements mesh optical neural network**.

---

### Phase 2 — PINN Calibration

Run PINN training:

```bash
python src/training/train_pinn.py
```

This learns the **thermal coupling model and phase compensation**.

---

### Phase 3 — SLiM Architecture

Train the recurrent SLiM model:

```bash
python src/training/train_slim_working.py
```

This executes the **100-layer recurrent optical neural network**.

---

# Reproducing Figures

All paper figures can be reproduced using the notebooks.

Example:

```bash
python notebooks/phase3/05_depth_sweep_efficient_fixed.py
```

This generates:

```
figures/phase3/Ph3_Depth_Scaling.png
```

---

# Hardware Used

Experiments were run on:

* GPU: **NVIDIA RTX 4050 Laptop GPU**
* VRAM: **6.44 GB**
* Framework: **PyTorch 2.5.1**
* CUDA: **12.1**

Memory optimization:

* gradient checkpointing
* automatic mixed precision (AMP)

---

# Citation

If you use this code, please cite:

```
R. Raja,
Single-Layer Integrated Metasurfaces for Deep Photonic Computing
via Physics-Informed Teacher-Student Distillation,
2026.
```

---

# License

This project is released under the **MIT License**.

---

# Acknowledgements

This work builds on prior research in:

* photonic neural networks
* programmable photonic circuits
* physics-informed machine learning
* optical AI accelerators

We acknowledge the open research contributions from the photonics and AI communities.
