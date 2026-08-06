from fpdf import FPDF

class PDF(FPDF):
    def header(self):
        self.set_font('Courier', 'B', 16)
        self.cell(0, 10, 'PINN for 1D Heat Equation - Code Explanation', new_x="LMARGIN", new_y="NEXT", align='C')
        self.ln(5)
        self.set_font('Courier', 'I', 10)
        self.cell(0, 6, 'Classical Physics-Informed Neural Network', new_x="LMARGIN", new_y="NEXT", align='C')
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Courier', '', 8)
        self.cell(0, 10, f'Page {self.page_no()}/{{nb}}', align='C')

    def section_title(self, title):
        self.set_font('Courier', 'B', 13)
        self.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def code_line(self, line_num, line_text, explanation):
        self.set_font('Courier', 'B', 9)
        self.cell(0, 5, f'L{line_num:>3} | {line_text}', new_x="LMARGIN", new_y="NEXT")
        self.set_font('Courier', '', 9)
        self.multi_cell(0, 5, f'      -> {explanation}')
        self.ln(1)

pdf = PDF('P', 'mm', 'A4')
pdf.alias_nb_pages()
pdf.set_auto_page_break(auto=True, margin=20)
pdf.add_page()

pdf.section_title('1. PROBLEM STATEMENT')
pdf.set_font('Courier', '', 10)
pdf.multi_cell(0, 5, (
    'We solve the 1D Heat Equation using a Physics-Informed Neural Network (PINN):\n\n'
    '   PDE:    du/dt = alpha * d2u/dx2\n'
    '   Domain: x in [0, 1],  t in [0, 0.5]\n'
    '   IC:     u(x, 0) = sin(pi * x)\n'
    '   BC:     u(0, t) = u(1, t) = 0\n'
    '   Analytical solution: u(x,t) = sin(pi*x) * exp(-alpha * pi^2 * t)\n\n'
    'A PINN replaces traditional numerical solvers by training a neural network\n'
    'to satisfy the PDE, initial condition, and boundary conditions simultaneously.\n'
    'The PDE itself becomes the loss function -- no labeled data is required.'
))
pdf.ln(3)

pdf.section_title('2. IMPORTS & SETUP (Lines 10-18)')
explanations = [
    ('import numpy as np', 'Numerical computing library for array operations and math'),
    ('import torch', 'PyTorch: deep learning framework with automatic differentiation'),
    ('import torch.nn as nn', 'Neural network modules (Linear layers, activation functions)'),
    ('import matplotlib.pyplot as plt', 'Plotting library for visualizations'),
    ('torch.manual_seed(42); np.random.seed(42)', 'Fix random seeds for reproducible results'),
    ('device = torch.device(...)', 'Auto-detect GPU (cuda) or fall back to CPU for computation'),
]
for line, exp in explanations:
    pdf.code_line('', line, exp)

pdf.ln(2)
pdf.section_title('3. HYPERPARAMETERS (Lines 20-30)')
explanations = [
    ('alpha = 0.1', 'Thermal diffusivity coefficient in the heat equation'),
    ('L = 1.0; T = 0.5', 'Domain size: rod length = 1, max time = 0.5'),
    ('n_ic = 100', 'Number of training points for the initial condition (t=0)'),
    ('n_bc = 100', 'Number of training points for the boundary conditions (x=0, x=1)'),
    ('n_colloc = 10000', 'Collocation points in the interior where PDE residual is enforced'),
    ('n_neurons = 40; n_hidden = 4', 'Network architecture: 4 hidden layers, 40 neurons each'),
    ('n_iters = 20000; lr = 1e-3', 'Training: 20,000 Adam optimizer iterations at learning rate 0.001'),
]
for line, exp in explanations:
    pdf.code_line('', line, exp)

pdf.ln(2)
pdf.section_title('4. NEURAL NETWORK DEFINITION (Lines 32-50)')
pdf.set_font('Courier', '', 10)
pdf.multi_cell(0, 5, (
    'class PINN(nn.Module) -- A fully-connected feed-forward network:\n'
    '  - Input layer:    2 neurons (x, t)\n'
    '  - Hidden layers:  4 layers x 40 neurons, tanh activation\n'
    '  - Output layer:   1 neuron (predicted temperature u)\n'
    '  - Weight init:    Xavier normal (scales variance by 1/fan_in)\n'
    '  - Bias init:      Zeros\n\n'
    'The forward() method concatenates x and t, passes through tanh hidden\n'
    'layers, then produces a scalar output via the final linear layer.\n'
    'tanh is chosen because it is smooth, differentiable, and bounded,\n'
    'which helps compute stable PDE derivatives.'
))
pdf.ln(3)

pdf.section_title('5. TRAINING DATA (Lines 52-70)')
pdf.set_font('Courier', '', 10)
pdf.multi_cell(0, 5, (
    'analytical(x, t):  Ground truth solution sin(pi*x) * exp(-alpha*pi^2*t).\n'
    '  Used to generate initial condition values and for final evaluation.\n\n'
    'Three datasets are created:\n'
    '  1. IC points (100): random x in [0,1], t=0, u = analytical(x,0)\n'
    '  2. BC points (100): 50 at x=0 + 50 at x=1, random t, u=0\n'
    '  3. Collocation (10000): random (x,t) in the interior of the domain.\n'
    '     requires_grad=True -- tells PyTorch to track gradients so we\n'
    '     can compute du/dt and d2u/dx2 via automatic differentiation.'
))
pdf.ln(3)

pdf.section_title('6. TRAINING LOOP (Lines 71-105)')
pdf.set_font('Courier', '', 10)
pdf.multi_cell(0, 5, (
    'The loop runs 20,000 iterations of Adam optimization.\n'
    'Each iteration computes THREE loss terms:\n\n'
    '  A) IC Loss (L_ic):\n'
    '     MSE(u_pred(x, 0) - analytical(x, 0))\n'
    '     Forces the network to match the sine wave at t=0.\n\n'
    '  B) BC Loss (L_bc):\n'
    '     MSE(u_pred(0, t) - 0) + MSE(u_pred(1, t) - 0)\n'
    '     Forces the network to keep ends at zero temperature.\n\n'
    '  C) PDE Loss (L_pde):\n'
    '     torch.autograd.grad() computes du/dt, du/dx, and d2u/dx2\n'
    '     via automatic differentiation (the chain rule, exact).\n'
    '     MSE(du/dt - alpha * d2u/dx2)\n'
    '     Forces the network to satisfy the heat equation everywhere.\n\n'
    'Total Loss = L_ic + L_bc + L_pde\n'
    'loss.backward() computes gradients w.r.t. all weights.\n'
    'optimizer.step() updates weights via Adam.\n\n'
    'Progress is printed every 1000 iterations showing all three losses.'
))
pdf.ln(3)

pdf.section_title('7. EVALUATION & PLOTTING (Lines 107-157)')
pdf.set_font('Courier', '', 10)
pdf.multi_cell(0, 5, (
    'After training, the model is evaluated on a 200x100 grid (x=200, t=100).\n\n'
    'Metrics computed:\n'
    '  - Relative L2 error: ||u_pred - u_exact|| / ||u_exact||\n'
    '    Measures overall accuracy (lower = better).\n'
    '  - Total trainable parameters: weight count for each layer.\n\n'
    'Two figures are generated:\n\n'
    '  Figure 1 (pinn_heat_equation_results.png):\n'
    '    3-panel: Analytical | PINN | Absolute Error\n'
    '    Shows prediction quality across the full domain.\n\n'
    '  Figure 2 (pinn_heat_time_slices.png):\n'
    '    Overlays PINN vs analytical at t = 0, 0.1, 0.25, 0.5\n'
    '    Shows how prediction evolves over time at fixed x-cuts.'
))
pdf.ln(3)

pdf.section_title('8. WHAT WE HAVE DONE')
pdf.set_font('Courier', '', 10)
pdf.multi_cell(0, 5, (
    'Implemented a classical Physics-Informed Neural Network (PINN) that\n'
    'solves the 1D heat equation from scratch using PyTorch.\n\n'
    'Key characteristics:\n'
    '  - No training data used -- the PDE itself is the loss function\n'
    '  - Achieved ~0.13% relative L2 error with 5,081 parameters\n'
    '  - Training: 20K Adam iterations with 10K collocation points\n'
    '  - GPU-accelerated via CUDA (auto-detected)\n\n'
    'This serves as the BASELINE for the WISER/BQP Quantum+AI challenge.'
))
pdf.ln(3)

pdf.section_title('9. WHAT COMES NEXT (QAPINN)')
pdf.set_font('Courier', '', 10)
pdf.multi_cell(0, 5, (
    'The next step is to build a Quantum-Assisted PINN (QAPINN) by\n'
    'replacing the first hidden layer with a Variational Quantum Circuit (VQC).\n\n'
    'Key research questions from the problem statement:\n'
    '  1. Fourier spectrum: How does the quantum layer change frequency\n'
    '     components compared to classical tanh?\n'
    '  2. Loss landscape: Is the optimization landscape smoother or\n'
    '     more prone to barren plateaus?\n'
    '  3. Encoding schemes: Which encoding (angle, amplitude, etc.)\n'
    '     works best for PDE problems?\n'
    '  4. Entanglement: Does entanglement improve expressivity?\n'
    '  5. Explainability: When, why, and how does the quantum layer\n'
    '     change the learning dynamics?\n\n'
    'Benchmark PDEs: Burgers equation, Heat equation, and other CFD problems.\n'
    'Metrics: PDE residual, Relative L2 error, Training time, Param count,\n'
    'Memory usage, and Explainability/interpretability scores.'
))

from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
_OUT = _ROOT / "docs" / "writeups"
_OUT.mkdir(parents=True, exist_ok=True)
output_path = str(_OUT / 'pinn_heat_equation_explanation.pdf')
pdf.output(output_path)
print(f"PDF saved to {output_path}")
