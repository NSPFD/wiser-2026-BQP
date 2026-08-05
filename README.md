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
├── README.md          # this file
├── docs/              # technical report, challenge notes, write-ups
├── src/               # source code (PennyLane/Qiskit circuits, PINN models)
├── results/           # figures, plots, benchmark outputs, presentation slides
├── references.md      # citations and sources
├── LICENSE
└── .gitignore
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
