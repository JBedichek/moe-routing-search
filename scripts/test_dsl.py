#!/usr/bin/env python3
"""
Quick smoke test for the routing DSL and compilation pipeline.
Generates several routing functions, compiles them, and verifies
forward pass + gradient flow without full training.
"""

import torch
import sys
sys.path.insert(0, ".")

from routing_dsl.generator import RoutingFunctionGenerator, GeneratorConfig
from routing_dsl.compiler import compile_routing_graph


def test_generation_and_compilation():
    """Generate routing functions and verify they compile and run."""
    print("=" * 60)
    print("Testing Routing DSL: Generation + Compilation")
    print("=" * 60)
    
    d_model = 384
    d_hidden = 128
    n_experts = 8
    batch_size = 4
    seq_len = 32
    
    config = GeneratorConfig(
        min_depth=2,
        max_depth=5,
        max_binary_ops=2,
        max_total_ops=8,
    )
    gen = RoutingFunctionGenerator(config)
    
    # Test baselines first
    print("\n--- Baselines ---")
    for name, graph in [
        ("Standard Softmax", RoutingFunctionGenerator.standard_router()),
        ("Standard Top-K", RoutingFunctionGenerator.standard_topk_router()),
    ]:
        valid, msg = graph.validate()
        assert valid, f"Baseline {name} invalid: {msg}"
        
        router = compile_routing_graph(graph, d_model, d_hidden, n_experts)
        x = torch.randn(batch_size, seq_len, d_model)
        out = router(x)
        
        assert out.shape == (batch_size, seq_len, n_experts), f"Wrong output shape: {out.shape}"
        assert (out >= 0).all(), "Negative routing probabilities!"
        
        print(f"\n{name}:")
        print(router.describe())
        print(f"  Output sum per token (should be ~1.0): {out[0, 0].sum().item():.4f}")
    
    # Test random generation
    print("\n\n--- Random Candidates ---")
    n_generated = 0
    n_valid = 0
    n_forward_ok = 0
    n_grad_ok = 0
    
    graphs = gen.generate_batch(20)
    
    for i, graph in enumerate(graphs):
        n_generated += 1
        valid, msg = graph.validate()
        if not valid:
            print(f"  Candidate {i}: INVALID - {msg}")
            continue
        n_valid += 1
        
        try:
            router = compile_routing_graph(graph, d_model, d_hidden, n_experts)
            x = torch.randn(batch_size, seq_len, d_model, requires_grad=True)
            out = router(x)
            
            assert out.shape == (batch_size, seq_len, n_experts)
            n_forward_ok += 1
            
            # Test gradient flow
            loss = out.sum()
            loss.backward()
            
            has_grad = False
            for p in router.parameters():
                if p.grad is not None and p.grad.abs().sum() > 0:
                    has_grad = True
                    break
            
            if has_grad or router.routing_param_count() == 0:
                n_grad_ok += 1
            
            # Print details for first few
            if i < 5:
                print(f"\nCandidate {i} ({graph.fingerprint()}):")
                print(router.describe())
                out_sum = out[0, 0].sum().item()
                out_max = out[0, 0].max().item()
                out_min = out[0, 0].min().item()
                print(f"  Output: sum={out_sum:.4f} max={out_max:.4f} min={out_min:.4f}")
                
                # Check expert utilization
                assignments = out.argmax(dim=-1)  # (B, S)
                unique_experts = assignments.unique().numel()
                print(f"  Experts used: {unique_experts}/{n_experts}")
                
                # Router gradient norm
                grad_norm = sum(
                    p.grad.norm().item() ** 2 
                    for p in router.parameters() 
                    if p.grad is not None
                ) ** 0.5
                print(f"  Router gradient norm: {grad_norm:.6f}")
            
        except Exception as e:
            print(f"  Candidate {i}: FAILED - {e}")
    
    print(f"\n\n--- Summary ---")
    print(f"Generated:    {n_generated}")
    print(f"Valid graphs: {n_valid}")
    print(f"Forward OK:   {n_forward_ok}")
    print(f"Gradient OK:  {n_grad_ok}")
    
    assert n_forward_ok >= 15, f"Too few successful forward passes: {n_forward_ok}/20"
    print("\n✓ All tests passed!")


def test_diversity():
    """Check that the generator produces diverse routing functions."""
    print("\n\n" + "=" * 60)
    print("Testing Diversity of Generated Routing Functions")
    print("=" * 60)
    
    gen = RoutingFunctionGenerator(GeneratorConfig(
        min_depth=2, max_depth=6, max_binary_ops=3, max_total_ops=10,
    ))
    
    graphs = gen.generate_batch(50, deduplicate=True)
    
    # Analyze structural diversity
    depths = [g.depth for g in graphs]
    n_ops_list = [g.n_ops for g in graphs]
    
    # Count unique operation types used
    op_usage = {}
    for g in graphs:
        for node in g.nodes.values():
            if not node.is_input:
                op_usage[node.op_name] = op_usage.get(node.op_name, 0) + 1
    
    print(f"\nGenerated {len(graphs)} unique routing functions")
    print(f"Depth range: {min(depths)} - {max(depths)} (mean: {sum(depths)/len(depths):.1f})")
    print(f"Op count range: {min(n_ops_list)} - {max(n_ops_list)} (mean: {sum(n_ops_list)/len(n_ops_list):.1f})")
    print(f"\nOperation usage across all graphs:")
    for op, count in sorted(op_usage.items(), key=lambda x: -x[1]):
        print(f"  {op}: {count}")
    
    # Check binary op diversity
    n_with_binary = sum(
        1 for g in graphs 
        if any(n.is_binary for n in g.nodes.values())
    )
    print(f"\nGraphs with binary ops: {n_with_binary}/{len(graphs)}")
    
    # Terminal op diversity
    terminal_usage = {}
    for g in graphs:
        term = g.output_node.op_name
        terminal_usage[term] = terminal_usage.get(term, 0) + 1
    print(f"\nTerminal op distribution:")
    for op, count in sorted(terminal_usage.items(), key=lambda x: -x[1]):
        print(f"  {op}: {count}")
    
    print("\n✓ Diversity test complete!")


if __name__ == "__main__":
    test_generation_and_compilation()
    test_diversity()
