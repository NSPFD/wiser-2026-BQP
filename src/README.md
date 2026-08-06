# `src/` — Source Modules

Each subdirectory is an experiment / PDE module, importable as a Python package.

| Module | PDE / Problem | Owner |
|---|---|---|
| `burgers_1d/` | 1D Burgers' equation (PINN, QAPINN, FDM/FEM/spectral solvers, XAI) | Dishant |
| `burgers_2d/` | 2D Burgers' equation (PINN, QAPINN, solvers, XAI) | Dishant |
| `heat_equation/` | 1D/2D/3D heat equation (PINN + QAPINN variants, design methodology, entanglement topologies, measurement operators, learning study, XAI) | Sunil |
| `lid_driven_cavity/` | Lid-driven cavity QAPINN + full CFD challenge implementation | Harsha |
| `boussinesq/` | Boussinesq convection PINN & QAPINN | Sunil |
| `burgers_cfd/` | Burgers CFD (extended-form) QAPINN | Sunil |
| `openfoam_validation/` | OpenFOAM lid-cavity case + PINN/QAPINN comparators | Sunil |

