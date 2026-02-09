"""
Routing Graph Compiler
======================
Takes a RoutingGraph (DSL representation) and compiles it into an
executable PyTorch nn.Module that can be plugged into an MoE layer.

The compiled module:
- Takes token representations (batch, seq, d_model) as input
- Returns routing probabilities (batch, seq, n_experts) as output
- Has all internal learned parameters registered properly for optimization
"""

import torch
import torch.nn as nn
from typing import Dict, Optional
from .graph import RoutingGraph
from .operations import build_op, BINARY_OPS


class CompiledRouter(nn.Module):
    """A routing function compiled from a RoutingGraph."""
    
    def __init__(self, graph: RoutingGraph, d_model: int, d_hidden: int, n_experts: int, top_k: int = 2):
        super().__init__()
        self.graph = graph
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.n_experts = n_experts
        self.top_k = top_k
        
        # Build all operation modules
        self.op_modules = nn.ModuleDict()
        for nid in graph.topological_order():
            node = graph.nodes[nid]
            if node.is_input:
                continue  # input node has no module
            self.op_modules[str(nid)] = build_op(
                node.op_name, d_model, d_hidden, n_experts, top_k=top_k
            )
        
        # Store execution order (skip input)
        self._exec_order = [nid for nid in graph.topological_order() if nid != 0]
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq, d_model) token representations
        Returns:
            routing_probs: (batch, seq, n_experts) expert routing weights
        """
        # Buffer for intermediate results
        outputs: Dict[int, torch.Tensor] = {0: x}
        
        for nid in self._exec_order:
            node = self.graph.nodes[nid]
            module = self.op_modules[str(nid)]
            
            if node.op_name in BINARY_OPS:
                # Binary op: two inputs
                a = outputs[node.input_ids[0]]
                b = outputs[node.input_ids[1]]
                outputs[nid] = module(a, b)
            else:
                # Unary or terminal: one input
                inp = outputs[node.input_ids[0]]
                outputs[nid] = module(inp)
        
        # Return the output of the last node
        return outputs[max(self._exec_order)]
    
    def routing_param_count(self) -> int:
        """Count parameters in the routing function only."""
        return sum(p.numel() for p in self.parameters())
    
    def describe(self) -> str:
        """Human-readable description including param counts."""
        lines = [self.graph.describe()]
        lines.append(f"  Total routing params: {self.routing_param_count():,}")
        for nid in self._exec_order:
            node = self.graph.nodes[nid]
            module = self.op_modules[str(nid)]
            n_params = sum(p.numel() for p in module.parameters())
            if n_params > 0:
                lines.append(f"    [{nid}] {node.op_name}: {n_params:,} params")
        return "\n".join(lines)


def compile_routing_graph(
    graph: RoutingGraph,
    d_model: int,
    d_hidden: int,
    n_experts: int,
    top_k: int = 2,
) -> CompiledRouter:
    """Compile a RoutingGraph into an executable PyTorch module.
    
    Args:
        graph: The routing function graph from the DSL
        d_model: Token representation dimension
        d_hidden: Hidden dimension for intermediate routing computations
        n_experts: Number of experts in the MoE layer
        top_k: Number of experts selected per token (for topk_softmax)
    
    Returns:
        CompiledRouter module ready for use in an MoE layer
    """
    valid, msg = graph.validate()
    if not valid:
        raise ValueError(f"Invalid routing graph: {msg}")
    
    return CompiledRouter(graph, d_model, d_hidden, n_experts, top_k)
