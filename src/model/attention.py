"""
Multi-Head Attention with Rotary Position Encoding

Implements scaled dot-product attention with RoPE integration
for both self-attention and cross-attention.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional

from .rope import RotaryEmbedding


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention with Rotary Position Encoding support.

    Features:
    - Grouped Query/Key/Value projections
    - RoPE for position encoding
    - Optional causal masking for decoder
    - Efficient attention computation
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        max_len: int = 2048,
        use_rope: bool = True,
    ):
        """
        Args:
            embed_dim: Total embedding dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
            max_len: Maximum sequence length for RoPE
            use_rope: Whether to use Rotary Position Encoding
        """
        super().__init__()

        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.use_rope = use_rope

        # Projection layers
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        # Dropout
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # RoPE
        if use_rope:
            self.rope = RotaryEmbedding(self.head_dim, max_len)
        else:
            self.rope = None

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        """
        Forward pass for attention.

        Args:
            x: Query input tensor [batch, seq_len, embed_dim]
            context: Key/Value input for cross-attention [batch, ctx_len, embed_dim]
                    If None, performs self-attention
            mask: Attention mask [batch, 1, seq_len, ctx_len] or [batch, 1, 1, ctx_len]
                  1 = attend, 0 = mask out
            is_causal: Apply causal (autoregressive) masking

        Returns:
            Output tensor [batch, seq_len, embed_dim]
        """
        batch_size, seq_len, _ = x.shape

        # Determine if this is self-attention or cross-attention
        is_cross_attn = context is not None
        kv_input = context if is_cross_attn else x
        kv_len = kv_input.shape[1]

        # Project Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(kv_input)
        v = self.v_proj(kv_input)

        # Reshape: [batch, seq, embed] -> [batch, heads, seq, head_dim]
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, kv_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, kv_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE (only for self-attention, not cross-attention)
        if self.rope is not None and not is_cross_attn:
            q, k = self.rope(q, k, seq_len)

        # Compute attention scores: [batch, heads, seq, kv_len]
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Apply causal mask if needed
        if is_causal and not is_cross_attn:
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device),
                diagonal=1,
            )
            attn_scores = attn_scores.masked_fill(causal_mask, float("-inf"))

        # Apply attention mask
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float("-inf"))

        # Softmax and dropout
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)

        # Weighted sum of values: [batch, heads, seq, head_dim]
        attn_output = torch.matmul(attn_probs, v)

        # Reshape: [batch, heads, seq, head_dim] -> [batch, seq, embed]
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.embed_dim)

        # Output projection
        output = self.out_proj(attn_output)
        output = self.resid_dropout(output)

        return output
