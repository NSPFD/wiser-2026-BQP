from fpdf import FPDF
import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
OUT = str(_ROOT / "docs" / "writeups")
Path(OUT).mkdir(parents=True, exist_ok=True)

class PDF(FPDF):
    def header(self):
        self.set_font('Helvetica', 'B', 10)
        self.cell(0, 8, 'OpenFOAM CFD Data-Driven PINN Analysis', align='R')
        self.ln(10)
    def footer(self):
        self.set_y(-15)
        self.set_font('Helvetica', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}/{{nb}}', align='C')
    def chapter_title(self, title):
        self.set_font('Helvetica', 'B', 14)
        self.cell(0, 10, title)
        self.ln(8)
    def section_title(self, title):
        self.set_font('Helvetica', 'B', 11)
        self.cell(0, 8, title)
        self.ln(6)
    def body_text(self, txt):
        self.set_font('Helvetica', '', 10)
        self.multi_cell(0, 5.5, txt)
        self.ln(2)

pdf = PDF()
pdf.alias_nb_pages()
pdf.set_auto_page_break(auto=True, margin=20)

# ── Page 1: Title & Introduction ──────────────────────────────────────

pdf.add_page()
pdf.set_font('Helvetica', 'B', 22)
pdf.cell(0, 15, 'OpenFOAM CFD Data-Driven Analysis', align='C')
pdf.ln(12)
pdf.set_font('Helvetica', '', 14)
pdf.cell(0, 10, 'Classical PINN & QAPINN for Lid-Driven Cavity Flow', align='C')
pdf.ln(15)

pdf.set_font('Helvetica', 'B', 12)
pdf.cell(0, 8, 'Problem Statement')
pdf.ln(6)
pdf.body_text(
    "This report presents a data-driven analysis of a 2D lid-driven cavity flow problem "
    "using both classical Physics-Informed Neural Networks (PINN) and Quantum-Ansatz PINN "
    "(QAPINN). The reference data comes from OpenFOAM (icoFoam solver) for an incompressible, "
    "laminar Navier-Stokes simulation."
)

pdf.set_font('Helvetica', 'B', 12)
pdf.cell(0, 8, 'OpenFOAM Case Configuration')
pdf.ln(6)
pdf.body_text(
    "Solver:          icoFoam (transient, incompressible, laminar)\n"
    "Domain:          2D lid-driven cavity, L x L = 0.1 x 0.1 m\n"
    "Mesh:            20 x 20 structured hex cells (400 cells)\n"
    "Viscosity:       nu = 0.01 m^2/s\n"
    "Reynolds number: Re = U_lid * L / nu = 1.0 * 0.1 / 0.01 = 10\n"
    "Time range:      t = 0 to 0.5 s, dt = 0.005 s\n"
    "Snapshots:       5 time steps (t = 0.1, 0.2, 0.3, 0.4, 0.5)\n"
    "Boundary:        Top wall U = (1, 0, 0), other walls no-slip\n"
    "Data points:     400 cells x 5 times = 2000 training points"
)

# ── Page 2: OpenFOAM Data Overview ────────────────────────────────────

pdf.add_page()
pdf.chapter_title('1. OpenFOAM Data Overview')
pdf.body_text(
    "The OpenFOAM simulation solves the unsteady incompressible Navier-Stokes equations "
    "using the PISO algorithm. Fields extracted: velocity U = (u, v) and pressure p at "
    "cell centers. The data covers the transient development of the primary vortex in "
    "the lid-driven cavity."
)

if os.path.exists(f'{OUT}/of_overview.png'):
    pdf.image(f'{OUT}/of_overview.png', x=10, w=190)
    pdf.ln(3)
    pdf.set_font('Helvetica', 'I', 9)
    pdf.cell(0, 5, 'Figure 1: OpenFOAM lid-driven cavity data at t=0.5s.', align='C')
    pdf.ln(8)

pdf.add_page()
pdf.chapter_title('2. Flow Evolution')
pdf.body_text(
    "Time evolution of the u-velocity component and speed magnitude. "
    "The flow starts from rest and develops a primary clockwise vortex driven "
    "by the moving top wall (lid)."
)
if os.path.exists(f'{OUT}/of_evolution.png'):
    pdf.image(f'{OUT}/of_evolution.png', x=5, w=200)
    pdf.ln(3)
    pdf.set_font('Helvetica', 'I', 9)
    pdf.cell(0, 5, 'Figure 2: Flow field evolution across 5 time snapshots.', align='C')
    pdf.ln(8)

# ── Page 3: Classical PINN Results ────────────────────────────────────

pdf.add_page()
pdf.chapter_title('3. Classical PINN Results')
pdf.body_text(
    "The classical PINN uses a 4-layer MLP (128-128-128-128 neurons, tanh activation) "
    "with input (x, y, t) normalized to [0,1] and output fields normalized by their "
    "standard deviations. Training uses pure supervised learning (MSE loss) for 5000 "
    "epochs with Adam optimizer and cosine annealing.\n\n"
    "Results:\n"
    "  - u L2 relative error: 0.62%\n"
    "  - v L2 relative error: 0.56%\n"
    "  - p L2 relative error: 0.54%\n"
    "  - Parameters: 50,435\n"
    "  - Training time: 34 seconds\n"
    "  - All errors < 1% across all time steps"
)

if os.path.exists(f'{OUT}/pinn_vs_of.png'):
    pdf.add_page()
    pdf.image(f'{OUT}/pinn_vs_of.png', x=5, w=200)
    pdf.ln(3)
    pdf.set_font('Helvetica', 'I', 9)
    pdf.cell(0, 5, 'Figure 3: PINN vs OpenFOAM u-velocity comparison.', align='C')
    pdf.ln(8)

if os.path.exists(f'{OUT}/pinn_centerlines.png'):
    pdf.add_page()
    pdf.chapter_title('4. Centerline Profiles')
    pdf.body_text(
        "Centerline velocity profiles along horizontal (y=0.05) and vertical (x=0.05) "
        "midlines, plus pressure along the horizontal midline. Solid lines = OpenFOAM, "
        "dashed = PINN predictions."
    )
    pdf.image(f'{OUT}/pinn_centerlines.png', x=5, w=200)
    pdf.ln(3)
    pdf.set_font('Helvetica', 'I', 9)
    pdf.cell(0, 5, 'Figure 4: Centerline profiles: PINN vs OpenFOAM.', align='C')
    pdf.ln(8)

if os.path.exists(f'{OUT}/pinn_streamlines.png'):
    pdf.add_page()
    pdf.chapter_title('5. Streamlines and Speed Contours')
    pdf.body_text(
        "Streamline visualization at t=0.5s comparing OpenFOAM and PINN predictions. "
        "The PINN accurately captures the primary vortex structure."
    )
    pdf.image(f'{OUT}/pinn_streamlines.png', x=10, w=190)
    pdf.ln(3)
    pdf.set_font('Helvetica', 'I', 9)
    pdf.cell(0, 5, 'Figure 5: Streamlines at t=0.5s.', align='C')
    pdf.ln(8)

# ── QAPINN Section ────────────────────────────────────────────────────

pdf.add_page()
pdf.chapter_title('6. QAPINN Results')
pdf.body_text(
    "The Quantum-Ansatz PINN replaces the classical hidden layers with a parameterized "
    "quantum circuit. Architecture: Linear(3,3) -> QLayer(3 qubits, 2 layers) -> Linear(3,3).\n\n"
    "Quantum circuit design:\n"
    "  - 3 qubits with AngleEmbedding for input encoding\n"
    "  - 2 variational layers: RY-RZ single-qubit rotations + CNOT entanglement\n"
    "  - CNOT(0,1), CNOT(1,2) for linear entanglement topology\n"
    "  - Measurement: PauliZ expectation values\n\n"
    "Results:\n"
    "  - u L2 relative error: 45.05%\n"
    "  - v L2 relative error: 46.78%\n"
    "  - p L2 relative error: 57.22%\n"
    "  - Total parameters: 36 (24 classical + 12 quantum)\n"
    "  - Parameter reduction: 99.9% vs classical PINN"
)

if os.path.exists(f'{OUT}/qapinn_vs_pinn.png'):
    pdf.add_page()
    pdf.image(f'{OUT}/qapinn_vs_pinn.png', x=5, w=200)
    pdf.ln(3)
    pdf.set_font('Helvetica', 'I', 9)
    pdf.cell(0, 5, 'Figure 6: PINN vs QAPINN u-velocity comparison.', align='C')
    pdf.ln(8)

if os.path.exists(f'{OUT}/qapinn_centerlines.png'):
    pdf.add_page()
    pdf.image(f'{OUT}/qapinn_centerlines.png', x=5, w=200)
    pdf.ln(3)
    pdf.set_font('Helvetica', 'I', 9)
    pdf.cell(0, 5, 'Figure 7: Centerline profiles: PINN vs QAPINN vs OpenFOAM.', align='C')
    pdf.ln(8)

# ── Analysis & Conclusions ────────────────────────────────────────────

pdf.add_page()
pdf.chapter_title('7. Training Dynamics & Analysis')

if os.path.exists(f'{OUT}/pinn_losses.png'):
    pdf.image(f'{OUT}/pinn_losses.png', x=10, w=150)
    pdf.ln(3)
    pdf.set_font('Helvetica', 'I', 9)
    pdf.cell(0, 5, 'Figure 8: Classical PINN training loss.', align='C')
    pdf.ln(10)

if os.path.exists(f'{OUT}/qapinn_losses.png'):
    pdf.image(f'{OUT}/qapinn_losses.png', x=10, w=150)
    pdf.ln(3)
    pdf.set_font('Helvetica', 'I', 9)
    pdf.cell(0, 5, 'Figure 9: QAPINN training loss.', align='C')
    pdf.ln(10)

if os.path.exists(f'{OUT}/pinn_errors.png'):
    pdf.add_page()
    pdf.chapter_title('8. Error Analysis')
    pdf.image(f'{OUT}/pinn_errors.png', x=5, w=200)
    pdf.ln(3)
    pdf.set_font('Helvetica', 'I', 9)
    pdf.cell(0, 5, 'Figure 10: Error distribution and analysis.', align='C')
    pdf.ln(8)

pdf.add_page()
pdf.chapter_title('9. Comparative Analysis')
pdf.body_text(
    "Model Comparison Summary:\n\n"
    "Feature                  Classical PINN    QAPINN\n"
    "----------------------------------------------\n"
    "Total parameters         50,435            36\n"
    "u L2 error               0.62%             45.05%\n"
    "v L2 error               0.56%             46.78%\n"
    "p L2 error               0.54%             57.22%\n"
    "Training time            34s               20s\n"
    "Quantum advantage        None (NISQ)       99.9% param reduction\n\n"
    "Key Findings:\n\n"
    "1. Classical PINN achieves excellent accuracy (< 1% L2 error) on the "
    "OpenFOAM lid-driven cavity data through pure supervised learning.\n\n"
    "2. The QAPINN with only 36 parameters captures the qualitative flow "
    "pattern but with significantly higher error (~45-57%), demonstrating "
    "the expressiveness limitation of shallow quantum circuits.\n\n"
    "3. The 99.9% parameter reduction in QAPINN comes at the cost of "
    "approximately 80x higher relative error, reflecting the current "
    "NISQ (Noisy Intermediate-Scale Quantum) limitations.\n\n"
    "4. For CFD data-driven modeling, classical neural networks remain "
    "superior in accuracy for this problem size. Quantum approaches may "
    "show advantage for higher-dimensional parametric studies where "
    "parameter efficiency becomes critical.\n\n"
    "5. The OpenFOAM data quality is excellent (converged RANS solution), "
    "making supervised learning highly effective. Physics-informed "
    "constraints are less necessary when abundant high-quality data "
    "is available."
)

pdf.add_page()
pdf.chapter_title('10. Conclusions')
pdf.body_text(
    "This study demonstrates the application of both classical and quantum-enhanced "
    "neural networks to data-driven CFD modeling using OpenFOAM reference data.\n\n"
    "1. The classical PINN achieves sub-1% L2 error on all fields (u, v, p) with "
    "50,435 parameters and 34 seconds of training, validating the approach for "
    "lid-driven cavity flows at Re=10.\n\n"
    "2. The QAPINN reduces parameters by 99.9% (to just 36) but with ~45-57% "
    "error, illustrating the accuracy-parameter tradeoff in quantum machine learning.\n\n"
    "3. Input/output normalization is critical for PINN convergence. Raw coordinate "
    "values in [0, 0.1] caused the network to output near-zero predictions without "
    "proper normalization.\n\n"
    "4. For this specific problem (Re=10, 400 cells, 5 time steps), the classical "
    "PINN is the preferred approach. The quantum advantage in parameter efficiency "
    "does not yet translate to accuracy advantages for problems of this scale.\n\n"
    "5. Future work should explore QAPINN with deeper circuits, different "
    "entanglement topologies, and adaptive training strategies to improve "
    "quantum model accuracy."
)

pdf.output(f'{OUT}/openfoam_cavity_analysis.pdf')
print(f"Saved: {OUT}/openfoam_cavity_analysis.pdf")
