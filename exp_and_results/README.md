# `experiments/` — Training runs, checkpoints, and per-run outputs

Large or per-run artifacts, kept outside `src/` so importable code stays clean.

| Path | Contents |
|---|---|
| `burgers_1d/checkpoints/` | Trained models (`.pt`), training histories (`.pkl`), ground-truth arrays (`.npz`) |
| `burgers_1d/outputs/` | Figures from Burgers 1D runs, including `outputs/xai/` layer-2/3/4 plots |
| `burgers_2d/runs/` | Per-configuration runs (`pinn2d_xai`, `qpinn2d_xai`, `qpinn2d_seg0`, `scale2d_{2,4,6}q`) |
| `burgers_2d/outputs/xai2d/` | XAI figures + `manifest_burgers2d_4q_cpu.json` + `tables/` |
| `burgers_2d/legacy/` | Prior `qapinns_2d_burger/` runs and figures |
| `heat_equation/checkpoints/` | (placeholder — for future consolidated heat runs) |
| `lid_driven_cavity/pinn_cavity.pt` | Trained cavity PINN checkpoint |
| `openfoam_cavity_case/` | OpenFOAM case: time steps (`0`, `0.1`..`0.5`), `constant/{polyMesh, transportProperties}`, `system/`, `VTK/` output |

Large binaries are gitignored — expect empty subfolders on fresh clones. Regenerate via the training scripts in `src/<experiment>/`.
