"""
MoE Transformer
================
A standard transformer language model where every other FFN layer is
replaced with a Mixture-of-Experts layer. The routing function is 
a pluggable CompiledRouter from the DSL.

Architecture choices for the ~25M param "small" configuration:
- 6 layers, d_model=384, 6 heads, d_ff=1024
- MoE on layers 1, 3, 5 (0-indexed) with 8 experts
- Each expert is a standard FFN (up-project, activation, down-project)
- Shared embedding and output projection (weight tying)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass

from routing_dsl.compiler import CompiledRouter


@dataclass
class MoETransformerConfig:
    """Configuration for the MoE transformer."""
    vocab_size: int = 50257       # GPT-2 tokenizer
    max_seq_len: int = 512
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 6
    d_ff: int = 1024
    n_experts: int = 8
    moe_layers: tuple = (1, 3, 5)  # which layers get MoE
    d_router_hidden: int = 128     # hidden dim for routing computations
    top_k: int = 2                 # experts per token
    dropout: float = 0.1
    # Load balancing
    load_balance_weight: float = 0.01  # auxiliary loss coefficient
    # Router
    router_z_loss_weight: float = 0.001  # penalize large router logits


class Expert(nn.Module):
    """A single FFN expert: up-project -> activation -> down-project."""
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.up = nn.Linear(d_model, d_ff)
        self.down = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        return self.dropout(self.down(F.silu(self.up(x))))


class MoELayer(nn.Module):
    """
    Mixture of Experts layer with a pluggable routing function.
    
    Implements token-choice routing: each token selects top-k experts,
    weighted by the router's output probabilities.
    
    The routing function is a CompiledRouter from the DSL, making
    this layer agnostic to the specific routing mechanism.
    """
    def __init__(self, config: MoETransformerConfig, router: CompiledRouter):
        super().__init__()
        self.config = config
        self.router = router
        self.experts = nn.ModuleList([
            Expert(config.d_model, config.d_ff, config.dropout) 
            for _ in range(config.n_experts)
        ])
        self._aux_loss = 0.0
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq, d_model)
        Returns:
            output: (batch, seq, d_model) mixture of expert outputs
        """
        B, S, D = x.shape
        
        # Get routing weights from the compiled router
        router_probs = self.router(x)  # (B, S, n_experts)
        
        # Compute auxiliary load balancing loss
        self._aux_loss = self._compute_aux_loss(router_probs)
        
        # Select top-k experts per token
        top_k = min(self.config.top_k, self.config.n_experts)
        topk_probs, topk_indices = torch.topk(router_probs, top_k, dim=-1)
        
        # Renormalize top-k probabilities
        topk_probs = topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + 1e-8)
        
        # Compute expert outputs (simple loop — fine for 8 experts)
        # For production, you'd use megablocks or tutel, but for 
        # research evaluation this is clearer and plenty fast
        output = torch.zeros_like(x)
        for k in range(top_k):
            expert_idx = topk_indices[:, :, k]  # (B, S)
            weight = topk_probs[:, :, k:k+1]    # (B, S, 1)
            
            for e in range(self.config.n_experts):
                mask = (expert_idx == e)  # (B, S)
                if not mask.any():
                    continue
                # Gather tokens for this expert
                token_mask = mask.unsqueeze(-1).expand_as(x)
                expert_input = x[token_mask].view(-1, D)
                expert_output = self.experts[e](expert_input)
                # Scatter back with routing weight
                weight_mask = weight.expand_as(x)[token_mask].view(-1, D)
                output[token_mask] += (expert_output * weight_mask).view(-1)
        
        return output
    
    def _compute_aux_loss(self, router_probs: torch.Tensor) -> torch.Tensor:
        """Load balancing auxiliary loss (Switch Transformer style).
        
        Encourages uniform distribution of tokens across experts.
        L_aux = n_experts * sum_e(f_e * P_e)
        where f_e = fraction of tokens routed to expert e
              P_e = mean routing probability for expert e
        """
        # f_e: fraction of tokens where expert e has highest probability
        expert_assignments = router_probs.argmax(dim=-1)  # (B, S)
        n_tokens = expert_assignments.numel()
        
        f = torch.zeros(self.config.n_experts, device=router_probs.device)
        for e in range(self.config.n_experts):
            f[e] = (expert_assignments == e).float().sum() / n_tokens
        
        # P_e: mean routing probability per expert
        P = router_probs.mean(dim=[0, 1])  # (n_experts,)
        
        load_balance_loss = self.config.n_experts * (f * P).sum()
        
        # Router z-loss: penalize large pre-softmax logits for stability
        # We approximate this using entropy of the routing distribution
        router_entropy = -(router_probs * (router_probs + 1e-8).log()).sum(dim=-1).mean()
        z_loss = -router_entropy  # negative because we want HIGH entropy
        
        return (self.config.load_balance_weight * load_balance_loss + 
                self.config.router_z_loss_weight * z_loss)
    
    @property
    def aux_loss(self) -> torch.Tensor:
        return self._aux_loss


class TransformerBlock(nn.Module):
    """Standard transformer block with optional MoE FFN."""
    def __init__(
        self,
        config: MoETransformerConfig,
        use_moe: bool = False,
        router: Optional[CompiledRouter] = None,
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = nn.MultiheadAttention(
            config.d_model, config.n_heads, dropout=config.dropout, batch_first=True
        )
        self.ln2 = nn.LayerNorm(config.d_model)

        if use_moe:
            assert router is not None, "MoE layer requires a router"
            self.ffn = MoELayer(config, router)
            self.is_moe = True
        else:
            self.ffn = nn.Sequential(
                nn.Linear(config.d_model, config.d_ff),
                nn.SiLU(),
                nn.Linear(config.d_ff, config.d_model),
                nn.Dropout(config.dropout),
            )
            self.is_moe = False

        self.dropout = nn.Dropout(config.dropout)
        self._causal_mask_cache = {}

    def _get_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Get or create causal attention mask for the given sequence length."""
        if seq_len not in self._causal_mask_cache:
            # Create causal mask: upper triangular matrix of -inf, zeros on diagonal and below
            mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
            mask = mask.masked_fill(mask == 1, float('-inf'))
            self._causal_mask_cache[seq_len] = mask
        return self._causal_mask_cache[seq_len].to(device)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Self-attention with pre-norm
        h = self.ln1(x)
        seq_len = h.size(1)
        causal_mask = self._get_causal_mask(seq_len, h.device)
        attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask, need_weights=False)
        x = x + self.dropout(attn_out)
        
        # FFN (standard or MoE) with pre-norm
        h = self.ln2(x)
        x = x + self.ffn(h)
        
        return x
    
    @property
    def aux_loss(self) -> torch.Tensor:
        if self.is_moe:
            return self.ffn.aux_loss
        return 0.0


class MoETransformer(nn.Module):
    """
    Transformer language model with Mixture-of-Experts layers.
    
    The routing function in each MoE layer is provided externally as
    a CompiledRouter, making the entire routing mechanism pluggable.
    """
    def __init__(self, config: MoETransformerConfig, routers: Dict[int, CompiledRouter]):
        """
        Args:
            config: Model configuration
            routers: Dict mapping layer index -> CompiledRouter for MoE layers
        """
        super().__init__()
        self.config = config
        
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        
        self.layers = nn.ModuleList()
        for i in range(config.n_layers):
            use_moe = i in config.moe_layers
            router = routers.get(i) if use_moe else None
            self.layers.append(TransformerBlock(config, use_moe=use_moe, router=router))
        
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        
        # Weight tying
        self.lm_head.weight = self.token_emb.weight
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(
        self, 
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            input_ids: (batch, seq) token IDs
            labels: (batch, seq) target token IDs for language modeling
        Returns:
            dict with 'logits', 'loss', 'aux_loss', 'total_loss'
        """
        B, S = input_ids.shape
        device = input_ids.device
        
        positions = torch.arange(S, device=device).unsqueeze(0)
        x = self.dropout(self.token_emb(input_ids) + self.pos_emb(positions))
        
        # Forward through layers
        aux_losses = []
        for layer in self.layers:
            x = layer(x)
            if layer.is_moe:
                aux_losses.append(layer.aux_loss)
        
        x = self.ln_f(x)
        logits = self.lm_head(x)
        
        result = {"logits": logits}
        
        # Compute losses
        if labels is not None:
            lm_loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                labels.view(-1),
                ignore_index=-100,
            )
            result["loss"] = lm_loss
            result["aux_loss"] = sum(aux_losses) if aux_losses else torch.tensor(0.0, device=device)
            result["total_loss"] = lm_loss + result["aux_loss"]
        
        return result
    
    def param_count(self) -> Dict[str, int]:
        """Detailed parameter count."""
        total = sum(p.numel() for p in self.parameters())
        embedding = sum(p.numel() for p in self.token_emb.parameters())
        
        router_params = 0
        expert_params = 0
        for layer in self.layers:
            if layer.is_moe:
                router_params += sum(p.numel() for p in layer.ffn.router.parameters())
                expert_params += sum(p.numel() for p in layer.ffn.experts.parameters())
        
        backbone = total - embedding - router_params - expert_params
        
        return {
            "total": total,
            "embedding": embedding,
            "backbone": backbone,
            "router": router_params,
            "experts": expert_params,
        }


def build_moe_model(
    config: MoETransformerConfig,
    routers: Dict[int, CompiledRouter],
) -> MoETransformer:
    """Build an MoE transformer with the given routing functions."""
    return MoETransformer(config, routers)
