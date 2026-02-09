"""
Routing DSL Operations
======================
Each operation is a node type in the routing computation graph.
Operations are typed: they declare input/output tensor shapes so the
generator can compose them without dimension mismatches.

Shape convention:
    - "d" = model/token dimension
    - "e" = number of experts  
    - "h" = intermediate/hidden dimension (configurable)
    - "1" = scalar per token (reduced dimension)

Each op class defines:
    - input_types: list of shape codes for each input
    - output_type: shape code for output
    - build(input_dims, output_dims, **kwargs) -> nn.Module
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple
from enum import Enum, auto


class TensorType(Enum):
    """Shape types flowing through the routing graph."""
    TOKEN_DIM = auto()      # (batch, seq, d_model)
    HIDDEN = auto()         # (batch, seq, d_hidden)
    EXPERT_LOGITS = auto()  # (batch, seq, n_experts)
    EXPERT_PROBS = auto()   # (batch, seq, n_experts) normalized
    SCALAR = auto()         # (batch, seq, 1)


@dataclass
class OpSignature:
    """Type signature for an operation."""
    name: str
    input_types: List[TensorType]
    output_type: TensorType
    n_params: str  # formula string for param count, e.g. "d_in * d_out"
    description: str = ""


# ============================================================
# Unary Operations
# ============================================================

class LinearProject(nn.Module):
    """Learned linear projection: x @ W + b"""
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.proj = nn.Linear(d_in, d_out)
        # Kaiming init for ReLU-like downstream, scale down for routing stability
        nn.init.kaiming_normal_(self.proj.weight, a=math.sqrt(5))
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        return self.proj(x)


class Sigmoid(nn.Module):
    """Element-wise sigmoid — maps to (0, 1) for predicate-like behavior."""
    def forward(self, x):
        return torch.sigmoid(x)


class Tanh(nn.Module):
    """Element-wise tanh — maps to (-1, 1)."""
    def forward(self, x):
        return torch.tanh(x)


class ReLU(nn.Module):
    """Element-wise ReLU."""
    def forward(self, x):
        return F.relu(x)


class SiLU(nn.Module):
    """Element-wise SiLU/Swish — smooth gating, popular in modern transformers."""
    def forward(self, x):
        return F.silu(x)


class LayerNorm(nn.Module):
    """Layer normalization over last dimension."""
    def __init__(self, d: int):
        super().__init__()
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        return self.norm(x)


class Negation(nn.Module):
    """Logical NOT for values in (0, 1): 1 - x.
    Intended for use after sigmoid to create complementary predicates."""
    def forward(self, x):
        return 1.0 - x


class LearnedGating(nn.Module):
    """Element-wise multiplication by a learned vector.
    Like a per-dimension soft switch."""
    def __init__(self, d: int):
        super().__init__()
        self.gate = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.sigmoid(self.gate)


class SquaredActivation(nn.Module):
    """x^2 — creates quadratic interactions. Used in some recent architectures
    (e.g., Primer) and gives the router access to magnitude-based features."""
    def forward(self, x):
        return x * x


# ============================================================
# Binary Operations  
# ============================================================

class ElementwiseProduct(nn.Module):
    """Differentiable AND: element-wise product.
    For values in (0,1), this approximates logical conjunction."""
    def forward(self, x, y):
        return x * y


class ProbabilisticOr(nn.Module):
    """Differentiable OR: a + b - a*b.
    For independent Bernoulli variables, this is P(A or B)."""
    def forward(self, x, y):
        return x + y - x * y


class Addition(nn.Module):
    """Simple addition of two tensors."""
    def forward(self, x, y):
        return x + y


class ConcatProject(nn.Module):
    """Concatenate two tensors along last dim, then project back down.
    This is a general-purpose binary combiner that can learn arbitrary
    interactions between its inputs."""
    def __init__(self, d_in1: int, d_in2: int, d_out: int):
        super().__init__()
        self.proj = nn.Linear(d_in1 + d_in2, d_out)

    def forward(self, x, y):
        return self.proj(torch.cat([x, y], dim=-1))


class GatedCombination(nn.Module):
    """Learn to interpolate between two inputs: gate * x + (1 - gate) * y.
    The gate is a learned function of the concatenated inputs."""
    def __init__(self, d_in: int):
        super().__init__()
        self.gate_fn = nn.Sequential(
            nn.Linear(d_in * 2, d_in),
            nn.Sigmoid()
        )

    def forward(self, x, y):
        gate = self.gate_fn(torch.cat([x, y], dim=-1))
        return gate * x + (1.0 - gate) * y


class CrossAttention(nn.Module):
    """One input attends to the other. x is queries, y is keys/values.
    Single-head for simplicity. Useful for routing that conditions on
    learned expert representations."""
    def __init__(self, d: int, d_head: int = 32):
        super().__init__()
        self.d_head = d_head
        self.q_proj = nn.Linear(d, d_head)
        self.k_proj = nn.Linear(d, d_head)
        self.v_proj = nn.Linear(d, d_head)
        self.out_proj = nn.Linear(d_head, d)

    def forward(self, x, y):
        q = self.q_proj(x)
        k = self.k_proj(y)
        v = self.v_proj(y)
        attn = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.d_head), dim=-1)
        return self.out_proj(attn @ v)


# ============================================================
# Normalization / Output Operations (terminal nodes)
# ============================================================

class SoftmaxNorm(nn.Module):
    """Standard softmax normalization over expert dimension."""
    def forward(self, x):
        return F.softmax(x, dim=-1)


class SparsemaxNorm(nn.Module):
    """Sparsemax: projects onto probability simplex, producing sparse outputs.
    Euclidean projection onto the simplex."""
    def forward(self, x):
        return self._sparsemax(x, dim=-1)

    @staticmethod
    def _sparsemax(x, dim=-1):
        sorted_x, _ = torch.sort(x, descending=True, dim=dim)
        cumsum = torch.cumsum(sorted_x, dim=dim)
        arange = torch.arange(1, x.shape[dim] + 1, device=x.device, dtype=x.dtype)
        # Reshape arange for broadcasting
        shape = [1] * x.dim()
        shape[dim] = -1
        arange = arange.view(shape)
        support = (sorted_x - (cumsum - 1.0) / arange) > 0
        k = support.sum(dim=dim, keepdim=True).float()
        tau = (cumsum.gather(dim, (k - 1).long().clamp(min=0)) - 1.0) / k
        return torch.clamp(x - tau, min=0)


class TopKSoftmax(nn.Module):
    """Top-k selection followed by softmax over selected experts.
    Uses straight-through estimator for differentiability."""
    def __init__(self, k: int = 2):
        super().__init__()
        self.k = k

    def forward(self, x):
        topk_vals, topk_idx = torch.topk(x, self.k, dim=-1)
        topk_probs = F.softmax(topk_vals, dim=-1)
        # Scatter back to full expert dimension
        out = torch.zeros_like(x)
        out.scatter_(-1, topk_idx, topk_probs)
        # Straight-through: gradients flow through as if no masking happened
        return out + (x - x.detach()) * 0.0  # preserves grad graph


class SinkhornNorm(nn.Module):
    """Sinkhorn normalization: iteratively normalizes rows and columns
    to produce a doubly-stochastic routing matrix. This inherently
    enforces load balance at the token-batch level."""
    def __init__(self, n_iters: int = 5, temperature: float = 1.0):
        super().__init__()
        self.n_iters = n_iters
        self.temperature = temperature

    def forward(self, x):
        # x: (batch, seq, n_experts)
        log_alpha = x / self.temperature
        for _ in range(self.n_iters):
            log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-1, keepdim=True)
            log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-2, keepdim=True)
        return torch.exp(log_alpha)


# ============================================================
# Operation Registry
# ============================================================

# Maps operation names to (class, signature, factory_fn)
# factory_fn takes (d_model, d_hidden, n_experts, **kwargs) -> nn.Module

UNARY_OPS = {
    "linear_d_to_h": OpSignature(
        "linear_d_to_h", [TensorType.TOKEN_DIM], TensorType.HIDDEN, "d*h",
        "Project from token dim to hidden dim"
    ),
    "linear_h_to_h": OpSignature(
        "linear_h_to_h", [TensorType.HIDDEN], TensorType.HIDDEN, "h*h",
        "Project between hidden dims"
    ),
    "linear_h_to_e": OpSignature(
        "linear_h_to_e", [TensorType.HIDDEN], TensorType.EXPERT_LOGITS, "h*e",
        "Project from hidden to expert logits"
    ),
    "linear_d_to_e": OpSignature(
        "linear_d_to_e", [TensorType.TOKEN_DIM], TensorType.EXPERT_LOGITS, "d*e",
        "Project from token dim directly to expert logits"
    ),
    "sigmoid": OpSignature(
        "sigmoid", [TensorType.HIDDEN], TensorType.HIDDEN, "0",
        "Element-wise sigmoid"
    ),
    "tanh": OpSignature(
        "tanh", [TensorType.HIDDEN], TensorType.HIDDEN, "0",
        "Element-wise tanh"
    ),
    "relu": OpSignature(
        "relu", [TensorType.HIDDEN], TensorType.HIDDEN, "0",
        "Element-wise ReLU"
    ),
    "silu": OpSignature(
        "silu", [TensorType.HIDDEN], TensorType.HIDDEN, "0",
        "Element-wise SiLU/Swish"
    ),
    "layer_norm": OpSignature(
        "layer_norm", [TensorType.HIDDEN], TensorType.HIDDEN, "2*h",
        "Layer normalization"
    ),
    "negation": OpSignature(
        "negation", [TensorType.HIDDEN], TensorType.HIDDEN, "0",
        "Logical NOT: 1 - x (for sigmoid outputs)"
    ),
    "learned_gating": OpSignature(
        "learned_gating", [TensorType.HIDDEN], TensorType.HIDDEN, "h",
        "Per-dimension learned gate"
    ),
    "squared": OpSignature(
        "squared", [TensorType.HIDDEN], TensorType.HIDDEN, "0",
        "Element-wise squaring"
    ),
}

BINARY_OPS = {
    "elementwise_product": OpSignature(
        "elementwise_product", [TensorType.HIDDEN, TensorType.HIDDEN], TensorType.HIDDEN, "0",
        "Differentiable AND"
    ),
    "probabilistic_or": OpSignature(
        "probabilistic_or", [TensorType.HIDDEN, TensorType.HIDDEN], TensorType.HIDDEN, "0",
        "Differentiable OR: a + b - ab"
    ),
    "addition": OpSignature(
        "addition", [TensorType.HIDDEN, TensorType.HIDDEN], TensorType.HIDDEN, "0",
        "Element-wise addition"
    ),
    "concat_project": OpSignature(
        "concat_project", [TensorType.HIDDEN, TensorType.HIDDEN], TensorType.HIDDEN, "2*h*h",
        "Concatenate and project"
    ),
    "gated_combination": OpSignature(
        "gated_combination", [TensorType.HIDDEN, TensorType.HIDDEN], TensorType.HIDDEN, "2*h*h",
        "Learned interpolation gate"
    ),
}

TERMINAL_OPS = {
    "softmax": OpSignature(
        "softmax", [TensorType.EXPERT_LOGITS], TensorType.EXPERT_PROBS, "0",
        "Standard softmax"
    ),
    "sparsemax": OpSignature(
        "sparsemax", [TensorType.EXPERT_LOGITS], TensorType.EXPERT_PROBS, "0",
        "Sparsemax (sparse output)"
    ),
    "topk_softmax": OpSignature(
        "topk_softmax", [TensorType.EXPERT_LOGITS], TensorType.EXPERT_PROBS, "0",
        "Top-k selection + softmax"
    ),
    "sinkhorn": OpSignature(
        "sinkhorn", [TensorType.EXPERT_LOGITS], TensorType.EXPERT_PROBS, "0",
        "Sinkhorn normalization (inherent load balance)"
    ),
}

ALL_OPS = {**UNARY_OPS, **BINARY_OPS, **TERMINAL_OPS}


def build_op(name: str, d_model: int, d_hidden: int, n_experts: int, top_k: int = 2) -> nn.Module:
    """Factory function to instantiate an operation by name."""
    builders = {
        # Unary
        "linear_d_to_h": lambda: LinearProject(d_model, d_hidden),
        "linear_h_to_h": lambda: LinearProject(d_hidden, d_hidden),
        "linear_h_to_e": lambda: LinearProject(d_hidden, n_experts),
        "linear_d_to_e": lambda: LinearProject(d_model, n_experts),
        "sigmoid": lambda: Sigmoid(),
        "tanh": lambda: Tanh(),
        "relu": lambda: ReLU(),
        "silu": lambda: SiLU(),
        "layer_norm": lambda: LayerNorm(d_hidden),
        "negation": lambda: Negation(),
        "learned_gating": lambda: LearnedGating(d_hidden),
        "squared": lambda: SquaredActivation(),
        # Binary
        "elementwise_product": lambda: ElementwiseProduct(),
        "probabilistic_or": lambda: ProbabilisticOr(),
        "addition": lambda: Addition(),
        "concat_project": lambda: ConcatProject(d_hidden, d_hidden, d_hidden),
        "gated_combination": lambda: GatedCombination(d_hidden),
        # Terminal
        "softmax": lambda: SoftmaxNorm(),
        "sparsemax": lambda: SparsemaxNorm(),
        "topk_softmax": lambda: TopKSoftmax(k=top_k),
        "sinkhorn": lambda: SinkhornNorm(),
    }
    if name not in builders:
        raise ValueError(f"Unknown operation: {name}. Available: {list(builders.keys())}")
    return builders[name]()
