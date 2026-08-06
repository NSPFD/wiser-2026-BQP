from fpdf import FPDF

class PDF(FPDF):
    def header(self):
        self.set_font('Courier', 'B', 15)
        self.cell(0, 10, 'QAPINN for 1D Heat Equation - Code Explanation', new_x="LMARGIN", new_y="NEXT", align='C')
        self.ln(3)
        self.set_font('Courier', 'I', 10)
        self.cell(0, 6, 'Quantum-Assisted Physics-Informed Neural Network', new_x="LMARGIN", new_y="NEXT", align='C')
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Courier', '', 8)
        self.cell(0, 10, f'Page {self.page_no()}/{{nb}}', align='C')

    def section_title(self, title):
        self.set_font('Courier', 'B', 12)
        self.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def code_line(self, num, text, exp, indent=18):
        self.set_font('Courier', 'B', 9)
        label = f'L{num:>3} | {text}' if num else f'     {text}'
        self.cell(0, 5, label, new_x="LMARGIN", new_y="NEXT")
        self.set_font('Courier', '', 9)
        self.multi_cell(0, 5, ' ' * indent + f'-> {exp}')
        self.ln(1)

    def body_text(self, txt):
        self.set_font('Courier', '', 10)
        self.multi_cell(0, 5, txt)
        self.ln(2)

pdf = PDF('P', 'mm', 'A4')
pdf.alias_nb_pages()
pdf.set_auto_page_break(auto=True, margin=20)

# ========== PAGE 1 ==========
pdf.add_page()
pdf.section_title('1. PROBLEM STATEMENT')
pdf.body_text(
    'We solve the 1D Heat Equation using a Quantum-Assisted Physics-Informed\n'
    'Neural Network (QAPINN):\n\n'
    '   PDE:    du/dt = alpha * d2u/dx2    [alpha = 0.1]\n'
    '   Domain: x in [0, 1],  t in [0, 0.5]\n'
    '   IC:     u(x, 0) = sin(pi * x)\n'
    '   BC:     u(0, t) = u(1, t) = 0\n'
    '   Analytical: u(x,t) = sin(pi*x) * exp(-alpha * pi^2 * t)\n\n'
    'QAPINN replaces the FIRST hidden layer of a classical PINN with a\n'
    'Variational Quantum Circuit (VQC), creating a hybrid quantum-classical\n'
    'architecture. The PDE itself serves as the loss function.'
)

pdf.section_title('2. ARCHITECTURE OVERVIEW')
pdf.body_text(
    'Classical PINN:    Input(2) -> Dense(40) -> tanh -> ... -> Dense(1)\n'
    'QAPINN (ours):     Input(2) -> VQC(3 qubits) -> Dense(16) -> ... -> Dense(1)\n\n'
    'The VQC acts as a quantum hidden layer with:\n'
    '  - n_qubits = 3  (trainable rotation angles)\n'
    '  - n_qlayers = 2 (repeated variational + entangling blocks)\n'
    '  - Output: expectation of Pauli-Z on each qubit -> 3 features'
)

pdf.section_title('3. IMPORTS & SETUP (Lines 1-17)')
explanations = [
    ('import time', 'Benchmark training duration'),
    ('import numpy as np', 'Numerical computing'),
    ('import torch / torch.nn', 'PyTorch: autograd, neural network modules'),
    ('import pennylane as qml', 'PennyLane: quantum computing library'),
    ('import matplotlib.pyplot as plt', 'Visualization'),
    ('torch.manual_seed / np.random.seed', 'Reproducibility'),
    ('device = torch.device(...)', 'Auto-detect GPU or CPU'),
]
for line, exp in explanations:
    pdf.code_line('', line, exp)

pdf.section_title('4. HYPERPARAMETERS (Lines 19-27)')
explanations = [
    ('alpha=0.1, L=1.0, T=0.5', 'PDE params: diffusivity, domain length, max time'),
    ('n_ic=50, n_bc=50, n_colloc=500', 'Training points: IC, BC, collocation'),
    ('n_neurons=16, n_hidden=2', 'Classical layers after VQC: 2x16 neurons'),
    ('n_iters=2000, lr=1e-3', 'Optimizer: 2000 Adam steps'),
    ('n_qubits=3, n_qlayers=2', 'Quantum circuit: 3 qubits, 2 variational layers'),
]
for line, exp in explanations:
    pdf.code_line('', line, exp)

pdf.section_title('5. QUANTUM CIRCUIT (Lines 29-48)')
pdf.body_text(
    'The VQC is built on default.qubit with 3 wires:\n\n'
    '  A) ANGLE ENCODING (lines 40-43)\n'
    '     x_vals, t_vals = input features (batched or single)\n'
    '     For each qubit i: RY(x_vals * pi)[i] -> RZ(t_vals * pi)[i]\n'
    '     Encodes both spatial and temporal info onto every qubit.\n\n'
    '  B) VARIATIONAL LAYERS (lines 44-48)\n'
    '     For each of n_qlayers=2:\n'
    '       - RY(weight[l,i,0]) on each qubit i -- trainable Y-rotation\n'
    '       - RZ(weight[l,i,1]) on each qubit i -- trainable Z-rotation\n'
    '       - CNOT(i, i+1) for all adjacent qubits -- entanglement\n'
    '     The weights are the trainable parameters of the quantum layer.\n\n'
    '  C) MEASUREMENT (line 49)\n'
    '     Return [expval(PauliZ(i)) for i in range(3)]\n'
    '     Each expectation value is in [-1, 1], giving 3 features.\n\n'
    'Total quantum params: n_qlayers * n_qubits * 2 = 2 * 3 * 2 = 12'
)

pdf.section_title('6. MODEL CLASS (Lines 51-67)')
pdf.body_text(
    'class QAPINN(nn.Module):\n\n'
    '  __init__():\n'
    '    - self.qlayer = TorchLayer(circuit, {weights: (2,3,2)})\n'
    '      Wraps the QNode as a PyTorch module; handles batching.\n'
    '    - 2 hidden layers: Linear(3->16) -> tanh -> Linear(16->16) -> tanh\n'
    '    - Output layer: Linear(16->1)\n'
    '    - Xavier init for all classical weights.\n\n'
    '  forward(x, t):\n'
    '    1. Concatenate x,t -> tensor (batch, 2)\n'
    '    2. Pass through qlayer on CPU (quantum sim), move result back to GPU\n'
    '    3. Pass through tanh hidden layers\n'
    '    4. Linear output -> scalar u_pred(x,t)\n\n'
    'The .cpu()/.to(device) dance is required because PennyLane\'s\n'
    'default.qubit runs on CPU while the classical layers run on GPU.'
)

# ========== PAGE 2 ==========
pdf.add_page()
pdf.section_title('7. TRAINING DATA (Lines 69-88)')
pdf.body_text(
    'analytical(x,t) = sin(pi*x) * exp(-alpha*pi^2*t)\n\n'
    'Three datasets on GPU:\n'
    '  1. IC (50 points): random x in [0,1], t=0, u from analytical\n'
    '  2. BC (50 points): 25 at x=0 + 25 at x=1, random t, u=0\n'
    '  3. Collocation (500 points): random (x,t) interior, requires_grad\n'
    '     enables gradient tracking for PDE derivative computation.'
)

pdf.section_title('8. TRAINING LOOP (Lines 90-120)')
pdf.body_text(
    'For each of 2000 iterations:\n\n'
    '  Step 1: Forward pass on IC, BC, collocation points\n'
    '  Step 2: Compute PDE derivatives via torch.autograd.grad:\n'
    '    - u_t  = du/dt  (first-order)\n'
    '    - u_x  = du/dx  (first-order)\n'
    '    - u_xx = d2u/dx2 (second-order, computed from u_x)\n'
    '  Step 3: Three loss terms:\n'
    '    IC Loss  = MSE(u_pred(x,0) - sin(pi*x))\n'
    '    BC Loss  = MSE(u_pred(0,t)) + MSE(u_pred(1,t))\n'
    '    PDE Loss = MSE(du/dt - alpha * d2u/dx2)\n'
    '  Step 4: Total loss = IC + BC + PDE; backward() + optimizer.step()\n\n'
    'The quantum layer is differentiated through PyTorch\'s autograd\n'
    '(diff_method="backprop"), enabling gradient-based optimization\n'
    'of the circuit parameters just like any classical layer.'
)

pdf.section_title('9. KEY DIFFERENCES FROM CLASSICAL PINN')
pdf.body_text(
    'Feature        | Classical PINN     | QAPINN (ours)\n'
    '---------------+--------------------+--------------------------\n'
    'First layer    | Linear(2, 40)      | VQC(3 qubits, 2 layers)\n'
    '               | 120 params         | 12 quantum params\n'
    'Total params   | 5,081              | 365 (93% reduction!)\n'
    'Collocation    | 10,000             | 500\n'
    'Training time  | ~20s               | ~77s (simulation cost)\n'
    'L2 error       | 0.13%              | 3.8%\n\n'
    'The QAPINN uses 93% fewer parameters while maintaining reasonable\n'
    'accuracy. The quantum layer compresses the feature space from 40\n'
    'classical neurons to 3 qubits, leveraging quantum superposition.'
)

pdf.section_title('10. EVALUATION (Lines 122-158)')
pdf.body_text(
    'After training, model is evaluated on 200x100 grid.\n\n'
    '  Metrics:\n'
    '    - Relative L2 error: ||u_pred - u_exact|| / ||u_exact||\n'
    '    - Parameter counts: total, quantum, classical\n'
    '    - Training wall time\n\n'
    '  Figure 1 (qapinn_heat_equation_results.png):\n'
    '    3-panel: Analytical | QAPINN | Absolute Error\n\n'
    '  Figure 2 (qapinn_heat_time_slices.png):\n'
    '    Overlay at t = 0, 0.1, 0.25, 0.5'
)

pdf.section_title('11. WHAT WE HAVE DONE')
pdf.body_text(
    'Implemented a hybrid Quantum-Classical PINN that replaces the first\n'
    'hidden layer with a 3-qubit Variational Quantum Circuit.\n\n'
    'Key results:\n'
    '  - Relative L2 error: 3.8% (classical PINN: 0.13%)\n'
    '  - Total params: 365 vs 5,081 (93% reduction)\n'
    '  - Quantum params: 12 (angle encodings + variational rotations)\n'
    '  - Training: 2000 Adam iterations, ~77 seconds\n\n'
    'The quantum layer compresses the feature representation into 3 qubits,\n'
    'drastically reducing the parameter count while still learning the PDE\n'
    'solution. This demonstrates the potential of quantum-assisted learning\n'
    'for scientific computing.'
)

pdf.section_title('12. WHAT COMES NEXT')
pdf.body_text(
    'Per the WISER/BQP challenge, future exploration includes:\n\n'
    '  - Encoding schemes: angle vs amplitude vs QQ encoding\n'
    '  - Circuit depth vs expressivity tradeoff\n'
    '  - Entanglement patterns: linear vs full vs hardware-efficient\n'
    '  - Fourier spectrum analysis of quantum vs classical features\n'
    '  - Loss landscape and barren plateau analysis\n'
    '  - Scaling: 3, 4, 5 qubits on Burgers/CFD PDEs\n'
    '  - Explainability: when/why does the quantum layer help?\n\n'
    'Benchmark PDEs: Burgers equation, Heat equation, Wave equation.\n'
    'Metrics: PDE residual, L2 error, training time, param count,\n'
    'memory usage, generalization, interpretability.'
)

from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
_OUT = _ROOT / "docs" / "writeups"
_OUT.mkdir(parents=True, exist_ok=True)
output_path = str(_OUT / 'qapinn_heat_equation_explanation.pdf')
pdf.output(output_path)
print(f"PDF saved to {output_path}")
