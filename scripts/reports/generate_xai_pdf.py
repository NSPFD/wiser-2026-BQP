from fpdf import FPDF

class PDF(FPDF):
    def header(self):
        self.set_font('Courier', 'B', 13)
        self.cell(0, 8, 'XAI Analysis: Classical PINN vs QAPINN', new_x="LMARGIN", new_y="NEXT", align='C')
        self.set_font('Courier', 'I', 9)
        self.cell(0, 5, 'Explainable AI Techniques for Physics-Informed Neural Networks', new_x="LMARGIN", new_y="NEXT", align='C')
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font('Courier', '', 8)
        self.cell(0, 10, f'Page {self.page_no()}/{{nb}}', align='C')

    def h1(self, t):
        self.set_font('Courier', 'B', 11)
        self.cell(0, 7, t, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def h2(self, t):
        self.set_font('Courier', 'B', 10)
        self.cell(0, 6, t, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def body(self, t):
        self.set_font('Courier', '', 9)
        self.multi_cell(0, 4.5, t)
        self.ln(2)

    def bul(self, t, ind=10):
        self.set_font('Courier', '', 9)
        x = self.get_x()
        self.set_x(x + ind)
        self.cell(3, 4.5, '-')
        self.multi_cell(0, 4.5, t)
        self.ln(0.5)


pdf = PDF('P', 'mm', 'A4')
pdf.alias_nb_pages()
pdf.set_auto_page_break(auto=True, margin=20)

# ===== PAGE 1 =====
pdf.add_page()
pdf.h1('1. WHY XAI FOR PINNs?')
pdf.body(
    'Physics-Informed Neural Networks (PINNs) are "black boxes" -- we see\n'
    'inputs and outputs but not how the network learns. XAI techniques make\n'
    'the learning process transparent, answering:\n'
    '  - What frequency components does each layer capture?'
)
pdf.bul('Which input features (x, t) matter most?')
pdf.bul('Where does the PDE residual error concentrate?')
pdf.bul('Does the quantum layer suffer from barren plateaus?')
pdf.bul('How efficiently do quantum vs classical layers represent features?')
pdf.ln(2)

pdf.h1('2. XAI TECHNIQUES IMPLEMENTED')
pdf.ln(1)

pdf.h2('A. Fourier Spectrum Analysis')
pdf.body(
    'Goal: Compare the frequency content of features learned by the classical\n'
    'first hidden layer (40 tanh neurons) vs the quantum VQC (3 qubits).\n\n'
    'Method:\n'
    '  1. Fix t=0.25, sample x in [0,1] at 512 points\n'
    '  2. Extract first-layer activations (classical: 40 values, quantum: 3)\n'
    '  3. Compute FFT along x for each feature\n'
    '  4. Average power spectra across features\n\n'
    'What to look for:\n'
    '  - PINNs have "spectral bias" toward low frequencies (F-principle)\n'
    '  - Quantum VQC may access different frequency bands\n'
    '  - Cumulative spectral energy shows information distribution'
)

pdf.h2('B. Sensitivity Analysis (Input Gradients)')
pdf.body(
    'Goal: Visualize how sensitive each model is to x vs t across the domain.\n\n'
    'Method:\n'
    '  - Compute |du/dx| and |du/dt| on a 100x100 grid via autograd\n'
    '  - High |du/dt| near t=0  -> model is adjusting to initial condition\n'
    '  - High |du/dx| near x=0,1 -> model is enforcing boundary conditions\n\n'
    'Interpretation:\n'
    '  - Classical PINN: broader sensitivity peaks\n'
    '  - QAPINN: more concentrated sensitivity (3 qubits focus attention)'
)

pdf.h2('C. PDE Residual Distribution')
pdf.body(
    'Goal: Map where the PDE constraint (ut - alpha*uxx = 0) is violated.\n\n'
    'Method:\n'
    '  - Compute PDE residual = |ut - alpha*uxx| on 100x100 grid\n'
    '  - Hotspots indicate where the model fails most\n\n'
    'Interpretation:\n'
    '  - Classical PINN: residual spreads evenly\n'
    '  - QAPINN: residual may concentrate at boundaries (limited capacity)'
)

pdf.h2('D. Barren Plateau / Gradient Variance')
pdf.body(
    'Goal: Detect barren plateaus -- exponentially vanishing gradients in\n'
    'quantum circuits that make training impossible for large n_qubits.\n\n'
    'Method:\n'
    '  - Sample 50 random parameter initializations\n'
    '  - Compute gradient of a simple loss w.r.t. all parameters\n'
    '  - Measure variance of gradients across samples\n\n'
    'Interpretation:\n'
    '  - High gradient variance -> healthy optimization landscape\n'
    '  - Low gradient variance -> barren plateau (bad)\n'
    '  - QAPINN with 3 qubits should have healthy gradients'
)

pdf.h2('E. Parameter Efficiency & Training Dynamics')
pdf.body(
    'Goal: Compare model complexity vs accuracy tradeoff.\n\n'
    'Metrics:\n'
    '  - Total parameters (classical vs quantum)\n'
    '  - Training loss convergence curves\n'
    '  - Relative L2 error on test grid\n'
    '  - Training time\n\n'
    'Key question: Can the quantum layer match classical accuracy with\n'
    'orders-of-magnitude fewer parameters?'
)

pdf.h2('F. Quantum Feature Analysis')
pdf.body(
    'Goal: Understand what the VQC outputs look like.\n\n'
    'Methods:\n'
    '  - Correlation matrix of 3 qubit outputs\n'
    '  - Histogram of Pauli-Z expectation values per qubit\n'
    '  - Activation magnitude distribution (quantum vs classical)\n\n'
    'Interpretation:\n'
    '  - Quantum outputs have mean near 0, std ~0.5 (Pauli-Z range [-1,1])\n'
    '  - Correlation between qubits shows entanglement effect\n'
    '  - Qubits with low variance may be "dead" (not contributing)'
)

# ===== PAGE 2 =====
pdf.add_page()
pdf.h1('3. RESULTS SUMMARY')
pdf.ln(1)

pdf.h2('Accuracy & Efficiency')
pdf.body(
    'Classical PINN:\n'
    '  - Parameters: 5,081\n'
    '  - Relative L2 error: 3.05%\n'
    '  - Training time: ~9s\n\n'
    'QAPINN (3 qubits, 2 layers):\n'
    '  - Parameters: 365 (12 quantum + 353 classical)\n'
    '  - Relative L2 error: 6.37%\n'
    '  - Training time: ~77s\n'
    '  - Parameter reduction: 92.8%'
)

pdf.h2('Fourier Spectrum')
pdf.body(
    'Both models show spectral bias toward low frequencies.\n'
    'The quantum VQC produces smoother features (fewer high-frequency\n'
    'components) compared to classical tanh activations.\n'
    'This suggests the VQC acts as a natural low-pass filter,\n'
    'which may help with PDE problems that have smooth solutions.'
)

pdf.h2('Gradient Statistics (Barren Plateau)')
pdf.body(
    'Classical PINN:\n'
    '  - Gradient variance: 4.12e-4\n'
    '  - Gradient mean: 5.81e-2\n\n'
    'QAPINN:\n'
    '  - Gradient variance: 3.72e-3 (9x larger!)\n'
    '  - Gradient mean: 1.19e-1 (2x larger!)\n\n'
    'The QAPINN has HEALTHIER gradient statistics than the classical\n'
    'PINN -- no barren plateau with 3 qubits. The gradients are\n'
    'larger and more varied, suggesting easier optimization.'
)

pdf.h2('Sensitivity Maps')
pdf.body(
    'Both models show highest |du/dt| near t=0 (adjusting to the\n'
    'initial condition) and highest |du/dx| near x=0,1 (enforcing\n'
    'Dirichlet boundary conditions).\n\n'
    'The QAPINN sensitivity is more concentrated, reflecting its\n'
    'lower capacity (365 vs 5081 params).'
)

pdf.h2('Quantum Feature Analysis')
pdf.body(
    'Qubit output statistics:\n'
    '  - Qubit 0: mean=-0.214, std=0.470\n'
    '  - Qubit 1: mean=-0.299, std=0.491\n'
    '  - Qubit 2: mean=0.130, std=0.087\n\n'
    'Qubits 0 and 1 have healthy variance (near 0.5), while qubit 2\n'
    'has low variance -- it may be underutilized.\n\n'
    'Correlation matrix shows moderate anti-correlation between\n'
    'qubits 0 and 1 (-0.68), suggesting the VQC is using entanglement\n'
    'to create diverse features.'
)

pdf.h1('4. WHAT THESE RESULTS MEAN')
pdf.body(
    '1. The quantum layer (3 qubits, 12 params) replaces a classical layer\n'
    '   with 120 parameters -- 90% reduction with 2x accuracy loss.\n\n'
    '2. No barren plateaus detected at 3 qubits -- gradients are healthy.\n\n'
    '3. The VQC acts as a low-pass filter (smoother features) which is\n'
    '   beneficial for PDEs with smooth solutions (heat equation).\n\n'
    '4. Qubit feature analysis reveals one qubit is underutilized --\n'
    '   suggesting that 2 qubits might suffice for this problem.\n\n'
    '5. Training takes 8x longer due to quantum circuit simulation.'
)

pdf.h1('5. FUTURE XAI EXTENSIONS')
pdf.body(
    'For the WISER/BQP challenge, additional XAI techniques to explore:\n\n'
    '  - SHAP/LIME for quantum feature attribution\n'
    '  - Loss landscape 2D projection (contour plots of loss vs params)\n'
    '  - Fourier spectrum vs n_qubits (how does qubit count affect freq?)\n'
    '  - Entanglement quantification (mutual info between qubits)\n'
    '  - Encoding scheme comparison (angle vs amplitude vs IQP)\n'
    '  - Circuit depth vs expressivity (n_qlayers sweep)\n'
    '  - Generalization gap (train vs test error vs param count)'
)

from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
_OUT = _ROOT / "docs" / "writeups"
_OUT.mkdir(parents=True, exist_ok=True)
output = str(_OUT / 'xai_analysis_explanation.pdf')
pdf.output(output)
print(f"Saved {output}")
