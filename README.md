# WISER Summer Program 2026 — BQP Challenge

## Analysis of Quantum-Assisted Physics-Informed Neural Networks for Computational Fluid Dynamics

- **Challenge partner:** BQP
- **Program:** WISER Quantum + AI Optimization Program 2026
- **Submission deadline:** August 7, 2026
- **Team Name**: Quantum Decoders
---

## 1. Project Title & Challenge Selected

This repository contains our team's submission for the **BQP Challenge**, which investigates **Quantum-Assisted Physics-Informed Neural Networks (QAPINNs)** — a hybrid quantum-classical model in which a variational quantum circuit (VQC) replaces part of a traditional Physics-Informed Neural Network (PINN).

Our objective is not to claim a QAPINN outperforms a classical PINN outright, but to explain **when**, **why**, and **how** a quantum layer changes the learning process, and what is gained or lost by including it.

---

## 2. Team Members & Contributions

See [`CONTRIBUTORS.md`](./CONTRIBUTORS.md) for the full contributor table.

Team: Sunil Karki, Dishant Gupta, Harsha Vennapusa.

---

## 3. Project Overview & Problem Statement

Physics-Informed Neural Networks (PINNs) solve PDEs by embedding the governing equations directly into the neural network's loss function. This project explores replacing part of that network with a variational quantum circuit, producing a QAPINN, and studies how this substitution affects:

- Learning dynamics and convergence behavior
- Expressivity and generalization
- Sensitivity to circuit design choices (encoding, entanglement, depth, qubit count)

**Benchmark PDEs implemented:**
- 1D & 2D Burgers' equation (`src/burgers_1d/`, `src/burgers_2d/`)
- 1D / 2D / 3D Heat equation (`src/heat_equation/`)
- Lid-Driven Cavity flow (`src/lid_driven_cavity/`, with OpenFOAM validation in `src/openfoam_validation/`)
- Boussinesq convection (`src/boussinesq/`)
- Burgers CFD extended form (`src/burgers_cfd/`)

---

## 4. Methods & Tools

**Frameworks:** PennyLane / Qiskit (variational quantum circuits, simulators); PyTorch (PINN backbone); custom XAI framework (Grad-CAM / saliency / PCA / Fourier / loss-landscape).

**Areas of investigation covered:**
- Data-encoding methods
- Measurement operators
- Circuit depth & entanglement structure
- Fourier-spectrum analysis
- Loss landscapes / barren plateaus
- Model expressivity & generalization
- Parameter reduction

_(All quantum work uses simulators — no physical QPU access required.)_

---

## 5. Repository Structure

```
wiser-2026-BQP/
├── README.md                # this file
├── CONTRIBUTORS.md          # team roles & contributions
├── CITATION.cff             # machine-readable citation
├── LICENSE
├── .gitignore
├── requirements.txt         # pip dependencies
├── environment.yml          # conda alternative
├── references.md            # citation notes (WIP)
│
├── docs/                    # technical report, presentation, methodology, writeups
├── src/                     # Python source packages (one per experiment/PDE)
├── notebooks/               # Jupyter notebooks (grouped by experiment)
├── exp_and_results/             # checkpoints, training runs, OpenFOAM case, figures
├── scripts/                 # PDF-report & notebook generators, utilities
```

See per-directory `README.md` files for details.

---

## 6. Reproducibility

```bash
git clone https://github.com/NSPFD/wiser-2026-BQP.git
cd wiser-2026-BQP
pip install -r requirements.txt
# or:  conda env create -f environment.yml && conda activate wiser-bqp-2026

# open a notebook:
jupyter notebook notebooks/burgers_1d/PINN_vs_QAPINN.ipynb
```

---

## 7. Required Deliverables Checklist

- [x] Technical report — [`docs/FINAL/technical_report.pdf`](./docs/technical_report.pdf)
- [x] Source code — [`src/`](./src/)
- [x] Reproducibility instructions — above
- [x] Presentation slides — [`docs/FINAL/final_presentation.pptx`](./docs/final_presentation.pptx)

---

## 8. Sources & References

- Curated research library: [`references/`](./docs/references/)
- Citation notes: [`references.md`](./references.md)
- Challenge brief: [`docs/challenge_brief.pdf`](./docs/raw/challenge_brief.pdf)

---

## 9. License

MIT — see [`LICENSE`](./LICENSE).
