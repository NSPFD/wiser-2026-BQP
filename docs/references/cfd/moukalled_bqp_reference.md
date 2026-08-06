# Citing the Moukalled FVM Book in the BQP Report

**Book:** F. Moukalled, L. Mangani, M. Darwish — *The Finite Volume Method in Computational Fluid Dynamics: An Advanced Introduction with OpenFOAM® and Matlab®* (Springer, 2016, Fluid Mechanics and Its Applications, Vol. 113, 817 pp.)

**BibTeX:** see `moukalled_fvm.bib` (companion file) — cite as `\cite{moukalled2016finitevolume}`.

---

## Where to cite it in the BQP report

### 1. Governing equations for your physics losses (PINN & QAPINN residuals)
**Cite Ch. 3** (Governing Equations and Boundary Conditions).
- Justifies the conservation-law form of the Navier–Stokes equations you encode as PINN residuals.
- Provides the definition of dimensionless numbers you used:
  - Reynolds, Grashof, Prandtl, Nusselt, Peclet (Re, Gr, Pr, Nu, Pe).
- Cite when stating the Boussinesq / buoyancy source term and the transient term ∂u/∂t in the loss function.

### 2. OpenFOAM as "ground truth" for the lid-driven cavity dataset
**Cite Ch. 15** (The SIMPLE Family of Algorithms — SIMPLE/SIMPLEC/PRIME/PISO) **and Ch. 7** (Discretization process in OpenFOAM / data structures).
- Your `my_cavity_case` is solved by **icoFoam**, a transient incompressible solver that uses **PISO** + **Rhie–Chow interpolation**.
- Cite to justify that the OpenFOAM reference fields (U, p) you parse from `0.1–0.5` time folders are a valid numerical ground truth for supervised PINN/QAPINN training.
- Ch. 7 explains the internal field / boundary field file formats behind the `U` and `p` files you parsed.

### 3. The classical numerical method PINNs are benchmarked against
**Cite Ch. 5** (Diffusion Problem Discretization), **Ch. 8** (Gradient computation), **Ch. 11–12** (Convection schemes, high-resolution/TVD), **Ch. 13** (Temporal discretization: Euler, Crank–Nicolson), **Ch. 14** (Under-relaxation, residuals, convergence).
- Frames your error analysis: your L2 error vs the classical FVM solution is a comparison between a mesh-free PINN/QAPINN and a discretized FVM solver on the same case.

### 4. Numerical method / machine-learning methodology section
**Cite Ch. 6** (The Finite Volume Method) and **Ch. 10** (Linear solvers: Jacobi, Gauss–Seidel, TDMA, multigrid).
- Motivates why a learned surrogate (PINN/QAPINN) is attractive vs iterative FVM solvers — cite for the "background on CFD numerics" subsection.

### 5. Validation / benchmark case definition (Lid-Driven Cavity)
**Cite Ch. 3 and Ch. 17** (Turbulence modeling) plus the standard Ghia et al. lid-driven cavity reference if you want a literature anchor.
- Defines your benchmark geometry and boundary conditions (no-slip walls, moving top lid, Re=10).
- Ch. 17 is only needed if you discuss extension to turbulent regimes.

---

## Suggested paragraph to include

> The reference CFD solutions used to train and validate the physics-informed
> networks were generated with the open-source finite volume solver OpenFOAM®
> (icoFoam). The finite volume discretization, including the PISO
> pressure–velocity coupling and Rhie–Chow interpolation implemented in
> OpenFOAM, is described in [Moukalled et al., 2016, Chs. 7 & 15]. This
> provides a well-established numerical ground truth against which the
> mesh-free PINN/QAPINN surrogates are compared.

---

## Companion file
- `moukalled_fvm.bib` — ready-to-use BibTeX entry.
