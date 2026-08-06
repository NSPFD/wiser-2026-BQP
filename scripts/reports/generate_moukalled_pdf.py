"""
PDF Report: Citing the Moukalled FVM Book in the BQP Report
"""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
out = str(_ROOT / "docs" / "references" / "cfd")
Path(out).mkdir(parents=True, exist_ok=True)
pdf = PdfPages(f"{out}/moukalled_bqp_reference.pdf")

def text_page(ax, title, content, y=0.93, fs=9.5):
    ax.axis('off')
    ax.text(0.5, 0.98, title, fontsize=16, fontweight='bold',
            ha='center', transform=ax.transAxes)
    ax.text(0.08, y, content, fontsize=fs, transform=ax.transAxes,
            fontfamily='monospace', va='top')

# Page 1: Title
fig, ax = plt.subplots(figsize=(11, 8.5)); ax.axis('off')
ax.text(0.5, 0.72, 'Citing the Moukalled FVM Book\nin the BQP Report',
        fontsize=24, fontweight='bold', ha='center', va='center', transform=ax.transAxes)
ax.text(0.5, 0.55, 'The Finite Volume Method in Computational Fluid Dynamics:\nAn Advanced Introduction with OpenFOAM\u00ae and Matlab\u00ae',
        fontsize=14, ha='center', transform=ax.transAxes, style='italic')
ax.text(0.5, 0.42, 'Moukalled, Mangani & Darwish \u2014 Springer, 2016 (Vol. 113, 817 pp.)',
        fontsize=12, ha='center', transform=ax.transAxes)
ax.text(0.5, 0.28, 'WISER/BQP Quantum Challenge',
        fontsize=12, ha='center', transform=ax.transAxes)
ax.text(0.5, 0.18, 'BibTeX key: moukalled2016finitevolume',
        fontsize=11, ha='center', transform=ax.transAxes, fontfamily='monospace')
pdf.savefig(fig); plt.close()

# Page 2: BibTeX + overview
fig, ax = plt.subplots(figsize=(11, 8.5))
content = r"""
  FULL CITATION
  ──────────────
  Moukalled, F., Mangani, L., Darwish, M. (2016). The Finite Volume Method in
  Computational Fluid Dynamics: An Advanced Introduction with OpenFOAM and
  Matlab. Springer, Fluid Mechanics and Its Applications, Vol. 113, 817 pp.
  DOI: 10.1007/978-3-319-16874-6

  BIBTEX ENTRY (file: moukalled_fvm.bib)
  ───────────────────────────────────────
  @book{moukalled2016finitevolume,
    author    = {Moukalled, F. and Mangani, L. and Darwish, M.},
    title     = {The Finite Volume Method in Computational Fluid Dynamics:
                 An Advanced Introduction with OpenFOAM and Matlab},
    series    = {Fluid Mechanics and Its Applications},
    volume    = {113},
    publisher = {Springer International Publishing},
    address   = {Cham},
    year      = {2016},
    doi       = {10.1007/978-3-319-16874-6},
    isbn      = {978-3-319-16873-9}
  }

  IN-TEXT USAGE: \cite{moukalled2016finitevolume}

  WHAT THE BOOK COVERS
  ────────────────────
  The definitive textbook on the Finite Volume Method (FVM) - the numerical
  method implemented in OpenFOAM. It links the mathematics of Navier-Stokes
  discretization with two concrete implementations: OpenFOAM (C++) and the
  authors' educational Matlab code uFVM.

  Structure: 4 Parts, 20 Chapters
  • Part I  (Ch. 2-7):  Vector calculus, conservation laws, non-
                        dimensionalization (Re, Gr, Pr, Nu, Pe), FVM
                        discretization, mesh topology, OpenFOAM structures
  • Part II (Ch. 8-14): Discretization of diffusion, gradients, linear
                        solvers, convection schemes, high-resolution/TVD
                        schemes, temporal schemes, sources & convergence
  • Part III (Ch. 15-16): Pressure-velocity coupling - SIMPLE/SIMPLEC/
                        PRIME/PISO, Rhie-Chow, staggered grids
  • Part IV (Ch. 17-19): Turbulence modeling (RANS, k-eps, k-omega, SST,
                        wall functions), boundary conditions, full
                        end-to-end OpenFOAM application
"""
text_page(ax, '1. Full Citation & Book Structure', content)
pdf.savefig(fig); plt.close()

# Page 3: Chapter mapping table
fig, ax = plt.subplots(figsize=(11, 8.5)); ax.axis('off')
ax.text(0.5, 0.97, '2. Chapter-to-Section Mapping for the BQP Report',
        fontsize=16, fontweight='bold', ha='center', transform=ax.transAxes)
cols = ['Chapter', 'Topic', 'Use in BQP Report']
data = [
    ['Ch. 3', 'Governing equations, boundary\nconditions, dimensionless\nnumbers (Re, Gr, Pr, Nu, Pe)',
     'Justifies the conservation-law\nform of the NS equations and the\ndimensionless numbers used in\nPINN/QAPINN residuals'],
    ['Ch. 7', 'OpenFOAM data structures,\nfield & boundary field formats',
     'Explains the U, p file formats\nparsed from the my_cavity_case\n0.1-0.5 time folders'],
    ['Ch. 15', 'SIMPLE/SIMPLEC/PISO,\nRhie-Chow interpolation',
     'Validates OpenFOAM icoFoam as\nnumerical ground truth for\nsupervised PINN training'],
    ['Ch. 5', 'Diffusion discretization',
     'Classical FVM counterpart for\nPINN benchmarking'],
    ['Ch. 11-12', 'Convection & high-resolution\n(TVD) schemes',
     'Baseline numerics for advection\ndominated flows'],
    ['Ch. 13', 'Temporal discretization\n(Euler, Crank-Nicolson)',
     'Matches the transient term\n∂u/∂t in PINN residuals'],
    ['Ch. 14', 'Under-relaxation, residuals,\nconvergence',
     'Frames the L2 error analysis vs\nFVM convergence criteria'],
    ['Ch. 17', 'Turbulence modeling\n(RANS, wall functions)',
     'For extending to turbulent\ncavity at higher Re (optional)'],
]
table = ax.table(cellText=[cols] + data, loc='center', cellLoc='center')
table.auto_set_font_size(False); table.set_fontsize(9); table.scale(1, 2.4)
for j in range(3):
    table[0, j].set_facecolor('lightblue')
    table[0, j].get_text().set_fontweight('bold')
for i in range(1, len(data) + 1):
    for j in range(3):
        if i % 2 == 0:
            table[i, j].set_facecolor('#f0f4fa')
pdf.savefig(fig); plt.close()

# Page 4: Suggested paragraph + summary
fig, ax = plt.subplots(figsize=(11, 8.5))
content = r"""
  READY-TO-PASTE PARAGRAPH
  ────────────────────────
  "The reference CFD solutions used to train and validate the physics-informed
  networks were generated with the open-source finite volume solver OpenFOAM
  (icoFoam). The finite volume discretization, including the PISO pressure-
  velocity coupling and Rhie-Chow interpolation implemented in OpenFOAM, is
  described in [Moukalled et al., 2016, Chs. 7 & 15]. This provides a
  well-established numerical ground truth against which the mesh-free
  PINN/QAPINN surrogates are compared."

  HOW TO CITE AT EACH REPORT SECTION
  ───────────────────────────────────
  • Problem formulation (governing equations)   -> Ch. 3
  • Data generation (OpenFOAM icoFoam run)      -> Ch. 7, 15
  • Baseline method (classical FVM numerics)    -> Ch. 5, 8, 11-14
  • Validation / benchmark case (lid cavity)    -> Ch. 3, 17
  • Error metrics & convergence discussion      -> Ch. 14

  COMPANION FILES
  ───────────────
  • moukalled_fvm.bib            - ready-to-use BibTeX entry
  • moukalled_bqp_reference.md   - markdown source of this PDF
"""
text_page(ax, '3. Suggested Citation Text', content, y=0.90)
pdf.savefig(fig); plt.close()

pdf.close()
print(f"Saved: {out}/moukalled_bqp_reference.pdf")
