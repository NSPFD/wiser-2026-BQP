"""
Extract key insights from the PINNs paper text and relate them to the QAPINN project.
"""
from fpdf import FPDF

class PDF(FPDF):
    def header(self):
        if self.page_no() == 1:
            self.set_font('Courier', 'B', 14)
            self.cell(0, 9, 'PINNs Paper: Key Insights & Project Relevance', new_x="LMARGIN", new_y="NEXT", align='C')
            self.set_font('Courier', 'I', 9)
            self.cell(0, 5, 'Raissi, Perdikaris & Karniadakis (2019) - "Physics-Informed Neural Networks"', new_x="LMARGIN", new_y="NEXT", align='C')
        else:
            self.set_font('Courier', 'B', 11)
            self.cell(0, 8, 'PINNs Paper - Key Insights & Project Relevance', new_x="LMARGIN", new_y="NEXT", align='C')
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font('Courier', '', 8)
        self.cell(0, 10, f'Page {self.page_no()}/{{nb}}', align='C')

    def heading(self, txt):
        self.set_font('Courier', 'B', 11)
        self.cell(0, 7, txt, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def bullet(self, text, indent=15):
        self.set_font('Courier', '', 9)
        x = self.get_x()
        self.set_x(x + indent)
        self.cell(4, 5, '-')
        self.multi_cell(0, 5, text)
        self.ln(1)

    def body(self, txt):
        self.set_font('Courier', '', 9)
        self.multi_cell(0, 5, txt)
        self.ln(2)


pdf = PDF('P', 'mm', 'A4')
pdf.alias_nb_pages()
pdf.set_auto_page_break(auto=True, margin=20)

# ===================== PAGE 1 =====================
pdf.add_page()

pdf.heading('1. THE CORE PROBLEM (Paragraph 1)')
pdf.body(
    'Training deep learning to learn nonlinear maps from few high-dimensional\n'
    'data pairs seems naive. However, physical/biological systems have vast\n'
    'amounts of PRIOR KNOWLEDGE that modern ML ignores.'
)

pdf.heading('2. PRIOR KNOWLEDGE AS REGULARIZATION')
pdf.bullet('Physical laws (PDEs/ODEs) contain structured prior information.')
pdf.bullet('This prior acts as a REGULARIZATION AGENT -- it constrains the space of')
pdf.bullet('admissible solutions to a manageable size (e.g., discarding non-physical')
pdf.bullet('flow solutions that violate mass conservation).')
pdf.bullet('Encoding structured information AMPLIFIES the information content of data.')
pdf.bullet('This enables the algorithm to quickly steer toward the right solution and')
pdf.bullet('GENERALIZE WELL even with FEW training examples.')

pdf.heading('3. EARLIER APPROACHES: GAUSSIAN PROCESSES (Paragraph 2)')
pdf.bullet('[5,6,7] used Gaussian Process regression tailored to linear operators.')
pdf.bullet('They inferred solutions AND provided uncertainty estimates.')
pdf.bullet('Extensions to nonlinear problems by Raissi et al. [9,10] for inference')
pdf.bullet('and system identification.')
pdf.bullet('LIMITATIONS of Gaussian Processes:')
pdf.bullet('  1. Must locally LINEARIZE nonlinear terms in time')
pdf.bullet('     -> Limited to discrete-time domains')
pdf.bullet('     -> Compromised accuracy in strongly nonlinear regimes')
pdf.bullet('  2. Bayesian nature requires PRIOR ASSUMPTIONS')
pdf.bullet('     -> Limits representation capacity')
pdf.bullet('     -> Robustness/brittleness issues for nonlinear problems [11]')

pdf.heading('4. THE PINN SOLUTION (Paragraph 3)')
pdf.body(
    'This work takes a DIFFERENT APPROACH: Deep Neural Networks as universal\n'
    'function approximators [12].'
)
pdf.bullet('Can directly tackle NONLINEAR problems without:')
pdf.bullet('  - Prior assumptions')
pdf.bullet('  - Linearization')
pdf.bullet('  - Local time-stepping')
pdf.bullet('Uses AUTOMATIC DIFFERENTIATION [13] to differentiate NNs w.r.t.')
pdf.bullet('input coordinates and model parameters.')
pdf.bullet('Result: PHYSICS-INFORMED NEURAL NETWORKS (PINNs) that respect:')
pdf.bullet('  - Symmetry')
pdf.bullet('  - Invariance')
pdf.bullet('  - Conservation principles from physical laws')
pdf.bullet('PINNs enable:')
pdf.bullet('  - New data-efficient physics-informed learning machines')
pdf.bullet('  - New classes of numerical solvers for PDEs')
pdf.bullet('  - New data-driven approaches for model inversion & system ID')

pdf.heading('5. GENERAL PDE FORMULATION')
pdf.body('Parametrized nonlinear PDEs of the general form:\n')
pdf.set_font('Courier', 'B', 10)
pdf.cell(0, 5, '    u_t + N[u; lambda] = 0', new_x="LMARGIN", new_y="NEXT")
pdf.set_font('Courier', '', 9)
pdf.ln(2)
pdf.bullet('u(t,x) = latent (hidden) solution')
pdf.bullet('N[.; lambda] = nonlinear operator parametrized by lambda')
pdf.bullet('Encapsulates: conservation laws, diffusion processes,')
pdf.bullet('advection-diffusion-reaction systems, kinetic equations')
pdf.bullet('Example: 1D Burgers equation -> N[u; lambda] = lambda1 * u * u_x - lambda2 * u_xx')
pdf.bullet('Subscripts denote partial differentiation in time or space.')

pdf.heading('6. TWO MAIN PROBLEM CLASSES')
pdf.bullet('1. DATA-DRIVEN SOLUTION of PDEs')
pdf.bullet('2. DATA-DRIVEN DISCOVERY of PDEs')

# ===================== PAGE 2 =====================
pdf.add_page()

pdf.heading('7. WHAT WE CAN USE FROM THIS PAPER IN OUR QAPINN PROJECT')
pdf.ln(2)

pdf.heading('A. Core PINN Methodology (already implemented)')
pdf.bullet('Loss function = IC_loss + BC_loss + PDE_residual_loss')
pdf.bullet('Automatic differentiation for PDE derivatives (u_t, u_x, u_xx)')
pdf.bullet('Feed-forward network with tanh activations')

pdf.heading('B. General PDE Formulation [EXTEND TO BURGERS]')
pdf.bullet('Our heat equation:  u_t = alpha * u_xx')
pdf.bullet('  -> This is a special case of u_t + N[u; lambda] = 0')
pdf.bullet('  -> N[u; lambda] = -alpha * u_xx')
pdf.bullet('Next PDE to try: BURGERS equation')
pdf.bullet('  -> u_t + lambda1 * u * u_x - lambda2 * u_xx = 0')
pdf.bullet('  -> lambda1 = 1 (advection), lambda2 = nu (viscosity)')
pdf.bullet('  -> Nonlinear! Tests the QAPINN in strong nonlinear regimes')

pdf.heading('C. Data-Driven Discovery [FUTURE WORK]')
pdf.bullet('The paper proposes TWO problem classes:')
pdf.bullet('  1. Data-driven SOLUTION: we predict u(t,x) given known PDE')
pdf.bullet('     -> This is what our QAPINN currently does')
pdf.bullet('  2. Data-driven DISCOVERY: we identify unknown PDE parameters')
pdf.bullet('     from data')
pdf.bullet('     -> Add lambda as trainable parameter to our model')
pdf.bullet('     -> Lambda loss: regularization or treat as extra variable')
pdf.bullet('     -> Can discover alpha, viscosity, etc. from data!')

pdf.heading('D. Few-Shot / Data-Efficient Learning [KEY QAPINN CLAIM]')
pdf.bullet('The paper proves prior knowledge amplifies data information content.')
pdf.bullet('QAPINN does this with EVEN FEWER parameters (93% reduction).')
pdf.bullet('The QUANTUM layer acts as a stronger prior/regularizer:')
pdf.bullet('  - Compresses feature space into 3 qubits')
pdf.bullet('  - Quantum superposition may capture richer correlations')
pdf.bullet('  - Fewer params -> lower memory, less overfitting')

pdf.heading('E. Comparison Metrics [EVALUATION FRAMEWORK]')
pdf.bullet('Paper demonstrates: L2 error, training time, data efficiency')
pdf.bullet('For our QAPINN project, track:')
pdf.bullet('  - Relative L2 error (vs analytical solution)')
pdf.bullet('  - PDE residual error (training convergence)')
pdf.bullet('  - Number of trainable parameters (quantum vs classical)')
pdf.bullet('  - Training time (wall clock)')
pdf.bullet('  - Generalization on unseen domains (extrapolation)')
pdf.bullet('  - Memory requirements (classical vs quantum)')

pdf.heading('F. The Limitations of GPs -> Argument FOR QAPINN')
pdf.bullet('Paper highlights Gaussian Process limitations:')
pdf.bullet('  - Need linearization for nonlinear PDEs')
pdf.bullet('  - Prior assumptions limit representation')
pdf.bullet('QAPINN inherits the strengths of PINNs (no linearization,')
pdf.bullet('no prior assumptions) AND adds quantum expressivity.')
pdf.bullet('The VQC can represent richer function classes than')
pdf.bullet('classical layers with the same number of parameters.')

pdf.heading('G. Extending QAPINN to Data-Driven Discovery')
pdf.bullet('Modify loss to include unknown PDE parameters:')
pdf.bullet('  loss = IC_loss + BC_loss + PDE_residual_loss(lambda)')
pdf.bullet('  where lambda is a trainable parameter')
pdf.bullet('If we have extra measurement data:')
pdf.bullet('  loss += data_loss(u_pred - u_measured)')
pdf.bullet('The QAPINN with its compact quantum layer could be')
pdf.bullet('especially powerful for this -- fewer params to fit,')
pdf.bullet('reducing identifiability issues in parameter estimation.')

pdf.heading('8. SUMMARY: PAPER -> PROJECT ROADMAP')
pdf.body(
    'From paper to our QAPINN project:\n\n'
    '  CURRENT: Classical PINN -> QAPINN (heat equation, L2=0.13%/3.8%)\n\n'
    '  NEXT STEPS (from paper insights):\n'
    '  1. Extend to Burgers equation (nonlinear benchmark)\n'
    '  2. Data-driven discovery: learn PDE parameters from data\n'
    '  3. Few-shot regime: train with fewer collocation points\n'
    '  4. Compare quantum vs classical expressivity (Fourier spectrum)\n'
    '  5. Generalize to unseen domains (extrapolation tests)\n'
    '  6. Loss landscape analysis (barren plateau detection)\n'
    '  7. Encoding scheme comparison (angle, amplitude, IQP)'
)

from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
_OUT = _ROOT / "docs" / "writeups"
_OUT.mkdir(parents=True, exist_ok=True)
output_path = str(_OUT / 'pinns_paper_summary.pdf')
pdf.output(output_path)
print(f"PDF saved to {output_path}")
