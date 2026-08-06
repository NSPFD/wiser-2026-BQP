from __future__ import annotations
from typing import Callable, Optional, Sequence, Any
import numpy as np
import torch 

class ModelAdapter:
    def __init__(self, forward: Callable[[torch.Tensor], torch.Tensor],
                 parameters: Optional[Sequence[torch.nn.Parameter]] = None,
                 device: str = "cpu", name: str = "model", d_in: int = 2):
        self._forward = forward
        self._params = list(parameters) if parameters is not None else []
        self.device = device
        self.name = name
        self.d_in = d_in

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        return self._forward(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        t = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            return self._forward(t).detach().cpu().numpy()

    @property
    def parameters(self) -> list:
        return self._params

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self._params))

    @property
    def is_quantum(self) -> bool:
        return isinstance(self, QuantumProbe) or getattr(self, "_quantum", False)


class TorchModelAdapter(ModelAdapter):
    def __init__(self, module: torch.nn.Module, device: str = "cpu",
                 name: str = "model", d_in: int = 2):
        super().__init__(forward=module.__call__,
                         parameters=list(module.parameters()),
                         device=device, name=name, d_in=d_in)
        self.module = module

class QuantumProbe(TorchModelAdapter):
    def __init__(self, module: torch.nn.Module, n_qubits: int,
                 q_weights: torch.nn.Parameter,
                 probs_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
                 state_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
                 head_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
                 n_layers: int = 8, reupload: bool = False,
                 device: str = "cpu", name: str = "qapinn", d_in: int = 2):
        super().__init__(module, device=device, name=name, d_in=d_in)
        self._quantum = True
        self.n_qubits = int(n_qubits)
        self.n_layers = int(n_layers)
        self.reupload = bool(reupload)
        self.q_weights = q_weights
        self._probs_fn = probs_fn
        self._state_fn = state_fn
        self._head_fn = head_fn

    def probs(self, X: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        w = self.q_weights if weights is None else weights
        return self._probs_fn(X, w)

    def statevector(self, X: torch.Tensor, weights: Optional[torch.Tensor] = None):
        if self._state_fn is None:
            raise NotImplementedError("This QuantumProbe was built without a state_fn.")
        w = self.q_weights if weights is None else weights
        return self._state_fn(X, w)

    def has_state(self) -> bool:
        return self._state_fn is not None

    def head(self, probs: torch.Tensor) -> torch.Tensor:
        if self._head_fn is None:
            raise NotImplementedError("This QuantumProbe was built without a head_fn.")
        return self._head_fn(probs)

    @classmethod
    def from_qapinn(cls, model, device: str = "cpu", name: Optional[str] = None,
                    d_in: int = 2) -> "QuantumProbe":
        """
        Build a probe straight from the uploaded ``models.QAPINN`` instance.

        Relies only on the public attributes that class already exposes:
        ``n_qubits, n_layers, reupload, q_weights, _probs, statevector, head``.
        """
        return cls(
            module=model,
            n_qubits=model.n_qubits,
            q_weights=model.q_weights,
            probs_fn=lambda X, w: model.qnode(X, w).to(X.dtype),
            state_fn=lambda X, w: model.statevector(X) if w is model.q_weights
                                   else _state_with_weights(model, X, w),
            head_fn=model.head,
            n_layers=getattr(model, "n_layers", 8),
            reupload=getattr(model, "reupload", False),
            device=device,
            name=name or f"qapinn_{model.n_qubits}q",
            d_in=d_in,
        )


def _state_with_weights(model, X, w):
    import pennylane as qml
    sq = model.__class__.__mro__ 
  
    from types import MethodType  # noqa
    import importlib
    m = importlib.import_module(model.__module__)
    sq = m.make_qnode(model.n_qubits, model.n_layers, model.reupload, ret="state")
    return sq(X, w)
