# WISER Summer Program 2026 — BQP Challenge

## Quantum-Assisted Physics-Informed Neural Networks for Computational Fluid Dynamics

**Challenge partner:** BQP
**Program:** WISER Quantum + AI Optimization Program 2026
**Submission deadline:** August 7, 2026

---

## 1. Project Title & Challenge Selected

This repository contains our team's submission for the **BQP Challenge**, which investigates **Quantum-Assisted Physics-Informed Neural Networks (QAPINNs)** — a hybrid quantum-classical model in which a variational quantum circuit (VQC) replaces part of a traditional Physics-Informed Neural Network (PINN).

Our objective is not to claim a QAPINN outperforms a classical PINN outright, but to explain **when**, **why**, and **how** a quantum layer changes the learning process, and what is gained or lost by including it.

---

## 2. Team Members & Contributions

| Name | Role | Contributions |
|---|---|---|
| Sunil Karki | _(Quantum Research work & Analysis)_ | Solve the Heat equation and real CFD Problems|
| Dishant Gupta | Coauthor | Burger equations and xai metrics |
| _Teammate 3_ | _role_ | _fill in_ |

_(Max team size for this challenge is 3 participants.)_

---

## 3. Project Overview & Problem Statement

Physics-Informed Neural Networks (PINNs) solve PDEs by embedding the governing equations directly into the neural network's loss function. This project explores replacing part of that network with a variational quantum circuit, producing a QAPINN, and studies how this substitution affects:

- Learning dynamics and convergence behavior
- Expressivity and generalization
- Sensitivity to circuit design choices (encoding, entanglement, depth, qubit count)

**Benchmark PDE(s) selected:** _e.g. Burgers' equation / Heat equation / other CFD-related PDE — fill in once decided_

---

## 4. Proposed Solution

_Describe your team's specific QAPINN architecture and experimental plan here. E.g.:_

- Baseline classical PINN implementation for the chosen PDE
- QAPINN variant with a variational quantum circuit inserted at [location in network]
- Comparison framework across both models

---

## 5. Methods & Tools

**Frameworks:**
- PennyLane / Qiskit (variational quantum circuits, simulators)
- Classical ML framework (e.g. PyTorch / TensorFlow) for the PINN backbone
- Explainable AI (XAI) techniques for comparing learning behavior between models

**Areas of investigation covered:**
- Data-encoding methods
- Measurement operators
- Circuit depth & entanglement structure
- Fourier-spectrum analysis
- Loss landscapes / barren plateaus
- Model expressivity & generalization
- Parameter reduction

_(All quantum work is completed using simulators — no physical QPU access required.)_

---

## 6. Results, Findings & Recommendations

_To be completed as experiments progress. Recommended metrics to report:_

- PDE residual error
- Relative L2 error
- Training time
- Number of trainable parameters
- Memory requirements
- Explainability/interpretability metrics
- Performance on unseen domains

---

## 7. Limitations & Next Steps

_Document known constraints (e.g. simulator scale limits, circuit depth vs. noise trade-offs, dataset scope) and what further work would extend the study._

---

## 8. Sources & References

See [`references.md`](./references.md) for full citations.

Key resource: [BQP Challenge Document (WISER)](https://docs.google.com/document/d/1X4xGUgML3F0ZKSTy7G4qfpRp6xlghJrEY8CtPVjH-4o/edit?usp=sharing)

---

## 9. Repository Structure

```
wiser-2026-BQP/
├── README.md                   # this file
├── LICENSE
├── .gitignore
├── references.md               # citations and sources
│
├── docs/                       # technical report, challenge notes, write-ups (placeholder)
│
├── Burgers_1d/                 # Burgers 1D experiment — kept intact as a self-contained module
│   ├── *.py                    #   source (train, models, solvers, viz, ground_truth, etc.)
│   ├── xai/                    #   explainability layer (adapter, domain, layer2/3, scaling, ...)
│   ├── checkpoints/            #   trained models & ground-truth arrays (.pt / .pkl / .npz)
│   ├── outputs/                #   generated figures (.png)
│   └── *.ipynb                 #   experiment notebooks (PINN vs QAPINN, XAI)
│
├── Burgers_2d/                 # Burgers 2D experiment — kept intact as a self-contained module
│   ├── *.py                    #   source (train2d, train2d_q, qpinn2d, solvers, plots2d, ...)
│   ├── xai/                    #   explainability layer (adapter, domain, layer2/3, scaling, ...)
│   ├── runs/                   #   training runs (checkpoints + history per configuration)
│   ├── outputs/xai2d/          #   XAI figures & summary tables
│   ├── qapinns_2d_burger/      #   legacy runs & benchmark figures
│   └── *.ipynb                 #   experiment notebooks (PINN/QAPINN 2D, XAI)
│
├── notebooks/
│   └── tutorials/              # Wiser-program learning notebooks
│       ├── 02_qaoa_for_max_cut_and_gpt_qaoa.ipynb
│       ├── IQP - Wiser - June 2026.ipynb
│       └── PennyLane 101 - Wiser - June 2026.ipynb
│
├── src/
│   └── heat_equation/          # Heat-equation PINN/QAPINN + XAI source
│       ├── pinn_heat_1d_2d_3d.py
│       ├── qapinn_heat_day2equation.py
│       ├── qapinn_design_methodology.py
│       ├── qapinn_entanglement_topologies.py
│       ├── qapinn_learning_study.py
│       ├── qapinn_measurement_operators.py
│       └── xai_analysis.py
│
└── scripts/
    └── reports/                # One-shot PDF-report generation scripts (generate_*.py)
```

## 10. Required Deliverables Checklist

- [ ] Technical report (~5–15 pages) — `docs/`
- [ ] Source code — `src/`
- [ ] Reproducibility instructions — below / `docs/`
- [ ] Presentation slides — `results/`
- [ ] Summary of key findings — this README / `docs/`
- [ ] Recommendations for future research — this README / `docs/`

---

## Reproducibility Instructions

_Once code is added, document environment setup here, e.g.:_

```bash
git clone https://github.com/NSPFD/wiser-2026-BQP.git
cd wiser-2026-BQP
pip install -r requirements.txt
```
