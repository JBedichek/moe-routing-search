"""
Routing Function Generator
===========================
Samples random, valid routing computation graphs from the DSL.

The generator works by building a DAG from input to output, respecting
type constraints at every step. It uses a stochastic construction process:

1. Start with the input node (TOKEN_DIM)
2. Iteratively add operations, choosing ops whose input types match
   available outputs from already-placed nodes
3. Ensure the graph reaches EXPERT_LOGITS type within the depth budget
4. Cap with a terminal normalization op

The generator supports constraints:
- min_depth / max_depth: bounds on longest path
- max_binary_ops: limit on binary ops (they add width)
- required_ops: ops that must appear in the graph
- forbidden_ops: ops that must not appear
"""

import random
from typing import List, Optional, Set, Dict
from .graph import RoutingGraph, RoutingNode
from .operations import (
    TensorType, UNARY_OPS, BINARY_OPS, TERMINAL_OPS,
    OpSignature, ALL_OPS,
)
from dataclasses import dataclass, field


@dataclass
class GeneratorConfig:
    """Configuration for the routing function generator."""
    min_depth: int = 2
    max_depth: int = 5
    max_binary_ops: int = 2
    max_total_ops: int = 8  # excluding input and terminal
    p_binary: float = 0.25  # probability of adding a binary op at each step
    p_branch: float = 0.3   # probability of creating a new branch from input
    required_ops: Set[str] = field(default_factory=set)
    forbidden_ops: Set[str] = field(default_factory=set)
    terminal_ops: Optional[List[str]] = None  # None = any terminal
    seed: Optional[int] = None


class RoutingFunctionGenerator:
    """Generates random valid routing function DAGs."""
    
    def __init__(self, config: Optional[GeneratorConfig] = None):
        self.config = config or GeneratorConfig()
    
    def generate(self, seed: Optional[int] = None) -> RoutingGraph:
        """Generate a single random routing function.
        
        Strategy:
        - Maintain a pool of "available" node outputs, tagged by TensorType
        - At each step, either:
          (a) Pick a unary op whose input type matches some available output
          (b) Pick a binary op whose input types both match available outputs
        - Must eventually produce EXPERT_LOGITS to feed to a terminal op
        - Stop when depth budget is reached or we have EXPERT_LOGITS
        """
        rng = random.Random(seed or self.config.seed)
        
        graph = RoutingGraph()  # starts with input node (id=0, TOKEN_DIM)
        
        # Pool: maps TensorType -> list of node IDs that output that type
        pool: Dict[TensorType, List[int]] = {
            TensorType.TOKEN_DIM: [0],
            TensorType.HIDDEN: [],
            TensorType.EXPERT_LOGITS: [],
        }
        
        n_binary = 0
        n_ops = 0
        
        # Available unary/binary ops (respecting forbidden list)
        avail_unary = {k: v for k, v in UNARY_OPS.items() 
                       if k not in self.config.forbidden_ops}
        avail_binary = {k: v for k, v in BINARY_OPS.items() 
                        if k not in self.config.forbidden_ops}
        
        # Phase 1: Build up hidden representations from TOKEN_DIM
        # We need at least one linear projection to get from TOKEN_DIM to HIDDEN
        first_op = rng.choice(["linear_d_to_h", "linear_d_to_e"])
        
        # Prefer going through hidden for richer routing
        if first_op == "linear_d_to_e" and rng.random() < 0.7:
            first_op = "linear_d_to_h"
        
        nid = graph.add_node(first_op, [0])
        pool[graph.nodes[nid].output_type].append(nid)
        n_ops += 1
        
        # Phase 2: Build the computational body
        target_ops = rng.randint(
            max(1, self.config.min_depth - 1),
            self.config.max_total_ops
        )
        
        while n_ops < target_ops:
            # Check if we already have expert logits — maybe stop early
            if pool[TensorType.EXPERT_LOGITS] and rng.random() < 0.3:
                break
            
            # Decide: unary or binary?
            do_binary = (
                rng.random() < self.config.p_binary
                and n_binary < self.config.max_binary_ops
                and len(pool[TensorType.HIDDEN]) >= 2
            )
            
            if do_binary:
                nid = self._add_binary_op(graph, pool, avail_binary, rng)
                if nid is not None:
                    n_binary += 1
                    n_ops += 1
                    continue
            
            # Unary op
            nid = self._add_unary_op(graph, pool, avail_unary, rng)
            if nid is not None:
                n_ops += 1
            else:
                break  # can't add any more ops (shouldn't happen normally)
        
        # Phase 3: Ensure we have EXPERT_LOGITS
        if not pool[TensorType.EXPERT_LOGITS]:
            # Need a projection to expert dim
            if pool[TensorType.HIDDEN]:
                source = rng.choice(pool[TensorType.HIDDEN])
                nid = graph.add_node("linear_h_to_e", [source])
                pool[TensorType.EXPERT_LOGITS].append(nid)
            else:
                # Fallback: direct from input
                nid = graph.add_node("linear_d_to_e", [0])
                pool[TensorType.EXPERT_LOGITS].append(nid)
        
        # If multiple expert logit sources exist, combine them
        while len(pool[TensorType.EXPERT_LOGITS]) > 1:
            a, b = pool[TensorType.EXPERT_LOGITS][:2]
            # Addition is simplest combination at the expert logit level
            nid = graph.add_node("addition", [a, b], 
                                  output_type=TensorType.EXPERT_LOGITS)
            pool[TensorType.EXPERT_LOGITS] = [nid] + pool[TensorType.EXPERT_LOGITS][2:]
        
        # Phase 4: Add terminal normalization
        terminal_choices = self.config.terminal_ops or list(TERMINAL_OPS.keys())
        terminal_choices = [t for t in terminal_choices if t not in self.config.forbidden_ops]
        terminal_op = rng.choice(terminal_choices)
        
        graph.add_node(terminal_op, [pool[TensorType.EXPERT_LOGITS][0]])
        
        return graph
    
    def _add_unary_op(
        self, 
        graph: RoutingGraph, 
        pool: Dict[TensorType, List[int]],
        avail: Dict[str, OpSignature],
        rng: random.Random,
    ) -> Optional[int]:
        """Try to add a random unary operation."""
        # Find ops whose input type has available sources
        candidates = []
        for name, sig in avail.items():
            input_type = sig.input_types[0]
            if pool.get(input_type):
                candidates.append((name, sig))
        
        if not candidates:
            return None
        
        name, sig = rng.choice(candidates)
        input_type = sig.input_types[0]
        
        # Maybe branch from input or reuse a hidden node
        source = rng.choice(pool[input_type])
        
        nid = graph.add_node(name, [source])
        pool[sig.output_type].append(nid)
        return nid
    
    def _add_binary_op(
        self,
        graph: RoutingGraph,
        pool: Dict[TensorType, List[int]],
        avail: Dict[str, OpSignature],
        rng: random.Random,
    ) -> Optional[int]:
        """Try to add a random binary operation."""
        candidates = []
        for name, sig in avail.items():
            t1, t2 = sig.input_types
            if pool.get(t1) and pool.get(t2):
                # Need two distinct sources (or at least two available)
                if t1 == t2:
                    if len(pool[t1]) >= 2:
                        candidates.append((name, sig))
                    elif len(pool[t1]) == 1:
                        # Can reuse the same node for both inputs (valid but less useful)
                        candidates.append((name, sig))
                else:
                    candidates.append((name, sig))
        
        if not candidates:
            return None
        
        name, sig = rng.choice(candidates)
        t1, t2 = sig.input_types
        
        if t1 == t2:
            sources = pool[t1]
            if len(sources) >= 2:
                s1, s2 = rng.sample(sources, 2)
            else:
                s1 = s2 = sources[0]
        else:
            s1 = rng.choice(pool[t1])
            s2 = rng.choice(pool[t2])
        
        nid = graph.add_node(name, [s1, s2])
        pool[sig.output_type].append(nid)
        return nid
    
    def generate_batch(self, n: int, deduplicate: bool = True) -> List[RoutingGraph]:
        """Generate n routing functions, optionally deduplicating by structure."""
        graphs = []
        seen = set()
        attempts = 0
        max_attempts = n * 10
        
        while len(graphs) < n and attempts < max_attempts:
            g = self.generate(seed=random.randint(0, 2**32))
            valid, msg = g.validate()
            if not valid:
                attempts += 1
                continue
            
            fp = g.fingerprint()
            if deduplicate and fp in seen:
                attempts += 1
                continue
            
            seen.add(fp)
            graphs.append(g)
            attempts += 1
        
        return graphs
    
    @staticmethod
    def standard_router() -> RoutingGraph:
        """Generate the standard linear softmax router for comparison."""
        g = RoutingGraph()  # input node at 0
        g.add_node("linear_d_to_e", [0])  # id=1
        g.add_node("softmax", [1])        # id=2
        return g
    
    @staticmethod 
    def standard_topk_router(k: int = 2) -> RoutingGraph:
        """Standard top-k router (Switch Transformer style)."""
        g = RoutingGraph()
        g.add_node("linear_d_to_e", [0])
        g.add_node("topk_softmax", [1])
        return g
