# References

This document lists the sources used in the WISER × BQP 2026 Quantum Challenge submission
(*Analysis of Quantum-Assisted Physics-Informed Neural Networks for Computational Fluid Dynamics*,
Team **Quantum Decoder** — Gupta, Karki, Vennapusa, August 2026).
---

## Papers
1. **M. Raissi, P. Perdikaris, and G. E. Karniadakis.** "Physics-informed neural networks:
   A deep learning framework for solving forward and inverse problems involving nonlinear
   partial differential equations." *Journal of Computational Physics*, vol. 378,
   pp. 686–707, 2019. DOI: [10.1016/j.jcp.2018.10.045](https://doi.org/10.1016/j.jcp.2018.10.045).

2. **M. Schuld, R. Sweke, and J. J. Meyer.** "Effect of data encoding on the expressive power
   of variational quantum-machine-learning models." *Physical Review A*, vol. 103, no. 3,
   art. 032430, 2021. DOI: [10.1103/PhysRevA.103.032430](https://doi.org/10.1103/PhysRevA.103.032430);
   arXiv: [2008.08605](https://arxiv.org/abs/2008.08605).
   *(SSM theorem — Fourier-feature-map interpretation of VQCs; underpins Theorem 1 in the report.)*

3. **J. R. McClean, S. Boixo, V. N. Smelyanskiy, R. Babbush, and H. Neven.** "Barren plateaus
   in quantum neural network training landscapes." *Nature Communications*, vol. 9, art. 4812,
   2018. DOI: [10.1038/s41467-018-07090-4](https://doi.org/10.1038/s41467-018-07090-4).
   *(Basis of Theorem 2 in the report.)*

4. **D. A. Meyer and N. R. Wallach.** "Global entanglement in multiparticle systems."
   *Journal of Mathematical Physics*, vol. 43, no. 9, pp. 4273–4278, 2002.
   DOI: [10.1063/1.1497700](https://doi.org/10.1063/1.1497700).
   *(Meyer–Wallach measure Q used as entanglement diagnostic.)*

5. **A. Sedykh et al.** "Hybrid quantum physics-informed neural networks for simulating
   computational fluid dynamics in complex geometries." *Machine Learning: Science and Technology*,
   2024. *(Architectural precedent for the QAPINN sandwich topology adopted in this work.)*

6. **U. Ghia, K. N. Ghia, and C. T. Shin.** "High-Re solutions for incompressible flow using
   the Navier–Stokes equations and a multigrid method." *Journal of Computational Physics*,
   vol. 48, no. 3, pp. 387–411, 1982. DOI: [10.1016/0021-9991(82)90058-4](https://doi.org/10.1016/0021-9991(82)90058-4).
   *(Benchmark cross-validation for the lid-driven cavity FD solver at Re = 100.)*

7. **G. E. Karniadakis, I. G. Kevrekidis, L. Lu, P. Perdikaris, S. Wang, and L. Yang.**
   "Physics-informed machine learning." *Nature Reviews Physics*, vol. 3, pp. 422–440, 2021.
   DOI: [10.1038/s42254-021-00314-5](https://doi.org/10.1038/s42254-021-00314-5).
   *(Survey of the physics-informed ML landscape cited in §2 Related Work.)*

8. **N. Rahaman, A. Baratin, D. Arpit, F. Draxler, M. Lin, F. A. Hamprecht, Y. Bengio, and
   A. Courville.** "On the spectral bias of neural networks." *Proceedings of the 36th
   International Conference on Machine Learning (ICML)*, PMLR 97, pp. 5301–5310, 2019.
   arXiv: [1806.08734](https://arxiv.org/abs/1806.08734).
   *(The "F-principle" motivating the search for richer feature maps.)*

9. **M. Cerezo et al.** "Variational quantum algorithms." *Nature Reviews Physics*, vol. 3,
   pp. 625–644, 2021. DOI: [10.1038/s42254-021-00348-9](https://doi.org/10.1038/s42254-021-00348-9).
   *(Expressibility vs. trainability trade-off; cited in §2 Related Work.)*

10. **V. Bergholm et al.** "PennyLane: Automatic differentiation of hybrid quantum-classical
    computations." arXiv preprint [1811.04968](https://arxiv.org/abs/1811.04968), 2018
    (latest revision 2022). *(Simulator framework used for all quantum experiments.)*

11. **G. de Vahl Davis.** "Natural convection of air in a square cavity: a bench mark numerical
    solution." *International Journal for Numerical Methods in Fluids*, vol. 3, no. 3,
    pp. 249–264, 1983. DOI: [10.1002/fld.1650030305](https://doi.org/10.1002/fld.1650030305).
    *(Reference benchmark for the Boussinesq natural-convection cavity.)*

### Additional background papers curated in the local library


- **A. D. Jagtap and G. E. Karniadakis.** *Extended Physics-Informed Neural Networks (XPINNs):
  A generalized space-time domain decomposition based deep learning framework for nonlinear
  partial differential equations.* Journal reference — see local copy:
- **XPINN convergence analysis (2022).** *When do extended physics-informed neural networks (XPINNs)
- **N. Kumar Bharadwaj and K. R. Sreenivasan (2023).** *Hybrid quantum algorithms for flow problems.*
- **Benchmarking Quantum and Classical Algorithms for the 1D Burgers' Equation** —
- **Nature Communications paper on quantum machine learning (2021)** —
- **Recent arXiv preprints on quantum PINNs / QML for PDEs:** `2503.12244`, `2510.14099`,
- **Real-World CFD Benchmark Problems for QAPINN** —
- **Frontiers in Mechanics** — `fmech-08-925637.pdf` in

---

## Books

- **F. Moukalled, L. Mangani, and M. Darwish.** *The Finite Volume Method in Computational
  Fluid Dynamics: An Advanced Introduction with OpenFOAM® and Matlab®.* Fluid Mechanics
  and Its Applications, vol. 113. Springer International Publishing, Cham, 2016.
  ISBN 978-3-319-16873-9. DOI: [10.1007/978-3-319-16874-6](https://doi.org/10.1007/978-3-319-16874-6).
  *(Referenced for governing-equation conventions, OpenFOAM icoFoam PISO ground truth, and
  classical FVM baseline framing — see §§3.2, 5 of the report.)*

---

## Online resources

- **BQP × WISER 2026 Challenge Document** —
  [Google Doc](https://docs.google.com/document/d/1X4xGUgML3F0ZKSTy7G4qfpRp6xlghJrEY8CtPVjH-4o/edit?usp=sharing).
- **PennyLane documentation** — <https://docs.pennylane.ai/>.
- **Qiskit documentation** — <https://docs.quantum.ibm.com/> (formerly qiskit.org/documentation).
- **PyTorch documentation** — <https://pytorch.org/docs/stable/index.html>.
- **WISER Program** — <https://www.thewiser.org/> (WISER Quantum + AI Optimization Program 2026).

---

## Datasets & benchmarks

- **Lid-driven cavity (Re = 100).** Reference fields generated with an in-house Chorin
  projection FD solver on a staggered 65 × 65 grid, cross-validated against the
  Ghia et al. (1982) benchmark [Ref. 6]. OpenFOAM `icoFoam` reference case archived
  under [`exp_and_results/openfoam_cavity_case/`](./exp_and_results/) with time-step
  folders `0/`, `0.1`…`0.5/`, `constant/`, `system/`, and post-processed `VTK/` output.
- **1D Burgers' equation.** Ground truth from an independent spectral solver
  (`src/burgers_1d/solver_spectral.py`); FDM and FEM baselines from
  `solver_fdm.py` and `solver_fem.py` in the same module.
- **2D Burgers' equation.** Analytical Cole–Hopf travelling-wave solution on
  Ω = [0, 1]², as defined in §3.2 of the report.
- **1D heat equation.** Closed-form analytical solution
  u(x, t) = e^(−α π² t) sin(π x) on the unit interval.
- **2D Boussinesq natural convection.** Cross-checked against
  de Vahl Davis (1983) benchmark [Ref. 11].

No external / third-party datasets were downloaded.

---

## Software & libraries

- **PennyLane** ≥ 0.34 — variational quantum circuits, `default.qubit` statevector simulator,
  `qml.qnn.TorchLayer` for native mini-batching. Cite Bergholm et al., arXiv:1811.04968
  [Ref. 10]. See [`requirements.txt`](./requirements.txt).
- **Qiskit** ≥ 1.0 with **qiskit-aer** ≥ 0.13 — alternative circuit backend.
- **PyTorch** ≥ 2.0 — classical PINN backbone, autograd for physics residuals,
  Adam optimizer with gradient clipping. Cite: Paszke et al., *NeurIPS 2019*.
- **NumPy** ≥ 1.24, **SciPy** ≥ 1.10, **Matplotlib** ≥ 3.7, **pandas** ≥ 2.0, **scikit-learn** ≥ 1.3,
  **tqdm** ≥ 4.65 — standard scientific-Python stack.
- **Jupyter** ≥ 1.0, **ipykernel** ≥ 6.25, **notebook** ≥ 7.0 — for the notebooks under
  [`notebooks/`](./notebooks/).
- **reportlab** ≥ 4.0, **PyPDF2** ≥ 3.0 — used by the PDF-report generators in
  [`scripts/reports/`](./scripts/reports/).
- **OpenFOAM** (v9 / v2312 or later) — reference CFD solver (`icoFoam`) for the
  lid-driven cavity validation case; PISO velocity–pressure coupling with
  Rhie–Chow interpolation (see [Moukalled et al., 2016] above and

Full pinned versions: [`requirements.txt`](./requirements.txt) (pip) and
[`environment.yml`](./environment.yml) (conda).

---

## Presentation / teaching materials (internal)


- *Physics-Informed Deep Learning — Overview* (team presentation deck).
- *Week 2, Lecture 3* — WISER program teaching slides.

---

_All entries above are verified against the reference list of the submitted technical
 No fabricated
citations have been introduced._