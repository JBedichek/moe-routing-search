"""
Routing Graph
=============
Represents a routing function as a DAG of operations.
Each node is an operation from the DSL, edges are tensor data flow.
The graph is type-checked: each edge carries a TensorType and the
graph validates that operation inputs match expected types.
"""

import json
import hashlib
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple, Any
from .operations import TensorType, ALL_OPS, UNARY_OPS, BINARY_OPS, TERMINAL_OPS


@dataclass
class RoutingNode:
    """A node in the routing computation graph."""
    id: int
    op_name: str
    input_ids: List[int] = field(default_factory=list)  # IDs of input nodes
    output_type: Optional[TensorType] = None
    
    @property
    def is_input(self) -> bool:
        return self.op_name == "input"
    
    @property
    def is_terminal(self) -> bool:
        return self.op_name in TERMINAL_OPS
    
    @property
    def is_unary(self) -> bool:
        return self.op_name in UNARY_OPS
    
    @property
    def is_binary(self) -> bool:
        return self.op_name in BINARY_OPS
    
    @property
    def arity(self) -> int:
        if self.is_input:
            return 0
        if self.is_binary:
            return 2
        return 1  # unary or terminal
    
    def __repr__(self):
        inputs_str = f" <- {self.input_ids}" if self.input_ids else ""
        return f"Node({self.id}: {self.op_name}{inputs_str})"


class RoutingGraph:
    """
    A directed acyclic graph representing a routing function.
    
    The graph always has:
    - Exactly one input node (id=0) with output_type TOKEN_DIM
    - Exactly one terminal node (the last node) with output_type EXPERT_PROBS
    - All intermediate nodes connected in a valid DAG
    
    The graph is topologically sorted by construction: node IDs 
    increase in dependency order (a node can only reference nodes
    with lower IDs as inputs).
    """
    
    def __init__(self):
        self.nodes: Dict[int, RoutingNode] = {}
        self._next_id = 0
        # Always start with an input node
        self.add_node("input", [], output_type=TensorType.TOKEN_DIM)
    
    def add_node(
        self, 
        op_name: str, 
        input_ids: List[int], 
        output_type: Optional[TensorType] = None
    ) -> int:
        """Add a node to the graph. Returns the node ID."""
        node_id = self._next_id
        self._next_id += 1
        
        # Infer output type from op signature if not specified
        if output_type is None and op_name in ALL_OPS:
            output_type = ALL_OPS[op_name].output_type
        
        node = RoutingNode(
            id=node_id,
            op_name=op_name,
            input_ids=list(input_ids),
            output_type=output_type,
        )
        self.nodes[node_id] = node
        return node_id
    
    @property
    def input_node(self) -> RoutingNode:
        return self.nodes[0]
    
    @property
    def output_node(self) -> RoutingNode:
        """The terminal/output node (highest ID)."""
        return self.nodes[max(self.nodes.keys())]
    
    @property
    def depth(self) -> int:
        """Longest path from input to output."""
        depths = {0: 0}
        for nid in sorted(self.nodes.keys()):
            node = self.nodes[nid]
            if node.input_ids:
                depths[nid] = max(depths.get(iid, 0) for iid in node.input_ids) + 1
        return max(depths.values())
    
    @property
    def n_params_symbolic(self) -> int:
        """Count of learnable parameter slots (not exact, but indicative)."""
        count = 0
        for node in self.nodes.values():
            if node.op_name in ALL_OPS:
                formula = ALL_OPS[node.op_name].n_params
                if formula != "0":
                    count += 1  # at least one parameterized op
        return count
    
    @property 
    def n_ops(self) -> int:
        """Number of non-input nodes."""
        return len(self.nodes) - 1
    
    def topological_order(self) -> List[int]:
        """Return node IDs in valid execution order.
        Since IDs are assigned in dependency order, this is just sorted IDs."""
        return sorted(self.nodes.keys())
    
    def validate(self) -> Tuple[bool, str]:
        """Check that the graph is a valid routing function.
        Returns (is_valid, error_message)."""
        
        # Must have input node
        if 0 not in self.nodes:
            return False, "Missing input node (id=0)"
        
        if self.nodes[0].op_name != "input":
            return False, "Node 0 must be 'input'"
        
        # Output node must be terminal
        out = self.output_node
        if not out.is_terminal:
            return False, f"Output node must be a terminal op, got {out.op_name}"
        
        # Check all edges reference valid nodes
        for nid, node in self.nodes.items():
            for iid in node.input_ids:
                if iid not in self.nodes:
                    return False, f"Node {nid} references missing input {iid}"
                if iid >= nid:
                    return False, f"Node {nid} references non-preceding node {iid} (cycle!)"
        
        # Check arity
        for nid, node in self.nodes.items():
            if node.is_input:
                continue
            expected = node.arity
            got = len(node.input_ids)
            if expected != got:
                return False, f"Node {nid} ({node.op_name}): expected {expected} inputs, got {got}"
        
        # Check type compatibility
        for nid, node in self.nodes.items():
            if node.is_input:
                continue
            if node.op_name in ALL_OPS:
                sig = ALL_OPS[node.op_name]
                for i, iid in enumerate(node.input_ids):
                    expected_type = sig.input_types[i]
                    actual_type = self.nodes[iid].output_type
                    if actual_type != expected_type:
                        return False, (
                            f"Node {nid} ({node.op_name}) input {i}: "
                            f"expected {expected_type}, got {actual_type} "
                            f"from node {iid} ({self.nodes[iid].op_name})"
                        )
        
        return True, "OK"
    
    def fingerprint(self) -> str:
        """Unique hash for this routing graph structure (ignoring learned params)."""
        desc = []
        for nid in self.topological_order():
            node = self.nodes[nid]
            desc.append(f"{nid}:{node.op_name}:{node.input_ids}")
        return hashlib.md5("|".join(desc).encode()).hexdigest()[:12]
    
    def to_dict(self) -> Dict:
        """Serialize to dictionary."""
        return {
            "nodes": [
                {
                    "id": n.id,
                    "op_name": n.op_name,
                    "input_ids": n.input_ids,
                    "output_type": n.output_type.name if n.output_type else None,
                }
                for n in sorted(self.nodes.values(), key=lambda n: n.id)
            ]
        }
    
    @classmethod
    def from_dict(cls, d: Dict) -> "RoutingGraph":
        """Deserialize from dictionary."""
        g = cls.__new__(cls)
        g.nodes = {}
        g._next_id = 0
        for nd in d["nodes"]:
            node = RoutingNode(
                id=nd["id"],
                op_name=nd["op_name"],
                input_ids=nd["input_ids"],
                output_type=TensorType[nd["output_type"]] if nd["output_type"] else None,
            )
            g.nodes[nd["id"]] = node
            g._next_id = max(g._next_id, nd["id"] + 1)
        return g
    
    def describe(self) -> str:
        """Human-readable description of the routing function."""
        lines = [f"RoutingGraph (depth={self.depth}, ops={self.n_ops}, fingerprint={self.fingerprint()})"]
        for nid in self.topological_order():
            node = self.nodes[nid]
            if node.is_input:
                lines.append(f"  [{nid}] INPUT -> {node.output_type.name}")
            else:
                inputs = ", ".join(f"[{i}]" for i in node.input_ids)
                lines.append(f"  [{nid}] {node.op_name}({inputs}) -> {node.output_type.name}")
        return "\n".join(lines)
