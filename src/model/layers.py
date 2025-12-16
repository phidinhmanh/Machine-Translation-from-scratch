"""
Transformer Layer Components

Includes:
- SwiGLU Feed-Forward Network with SiLU activation
- RMSNorm normalization
- Encoder and Decoder blocks with Pre-LayerNorm architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .attention import MultiHeadAttention


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.

    More efficient than LayerNorm as it doesn't require computing mean.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute RMS
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SwiGLU(nn.Module):
    """
    SwiGLU Feed-Forward Network.

    Uses SiLU (Swish) activation with gating mechanism:
    output = W3(SiLU(W1(x)) * W2(x))

    Reference: GLU Variants Improve Transformer - https://arxiv.org/abs/2002.05202
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
        bias: bool = False,
    ):
        """
        Args:
            dim: Input/output dimension
            hidden_dim: Hidden dimension (default: 4 * dim * 2/3 rounded to multiple of 256)
            dropout: Dropout probability
            bias: Whether to use bias in linear layers
        """
        super().__init__()

        # Compute hidden dimension (following LLaMA scaling)
        if hidden_dim is None:
            hidden_dim = int(2 * dim * 4 / 3)
            # Round to nearest multiple of 256 for efficiency
            hidden_dim = 256 * ((hidden_dim + 255) // 256)

        self.w1 = nn.Linear(dim, hidden_dim, bias=bias)  # Gate projection
        self.w2 = nn.Linear(dim, hidden_dim, bias=bias)  # Up projection
        self.w3 = nn.Linear(hidden_dim, dim, bias=bias)  # Down projection
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU: SiLU(W1(x)) * W2(x)
        gate = F.silu(self.w1(x))
        up = self.w2(x)
        x = gate * up
        x = self.dropout(x)
        x = self.w3(x)
        return x


class TransformerEncoderBlock(nn.Module):
    """
    Transformer Encoder Block with Pre-LayerNorm architecture.

    Structure:
    x -> RMSNorm -> Self-Attention -> Add -> RMSNorm -> FFN -> Add
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ff_expansion: int = 4,
        dropout: float = 0.1,
        max_len: int = 2048,
    ):
        super().__init__()

        # Self-attention
        self.self_attn = MultiHeadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            max_len=max_len,
            use_rope=True,
        )
        self.norm1 = RMSNorm(embed_dim)

        # Feed-forward
        hidden_dim = embed_dim * ff_expansion
        self.ffn = SwiGLU(embed_dim, hidden_dim, dropout)
        self.norm2 = RMSNorm(embed_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Input tensor [batch, seq_len, embed_dim]
            src_mask: Source padding mask [batch, 1, 1, seq_len]

        Returns:
            Output tensor [batch, seq_len, embed_dim]
        """
        # Pre-norm self-attention
        residual = x
        x = self.norm1(x)
        x = self.self_attn(x, mask=src_mask)
        x = residual + self.dropout(x)

        # Pre-norm FFN
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = residual + self.dropout(x)

        return x


class TransformerDecoderBlock(nn.Module):
    """
    Transformer Decoder Block with Pre-LayerNorm architecture.

    Structure:
    x -> RMSNorm -> Masked Self-Attention -> Add
      -> RMSNorm -> Cross-Attention -> Add
      -> RMSNorm -> FFN -> Add
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ff_expansion: int = 4,
        dropout: float = 0.1,
        max_len: int = 2048,
    ):
        super().__init__()

        # Masked self-attention
        self.self_attn = MultiHeadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            max_len=max_len,
            use_rope=True,
        )
        self.norm1 = RMSNorm(embed_dim)

        # Cross-attention (no RoPE for cross-attention)
        self.cross_attn = MultiHeadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            max_len=max_len,
            use_rope=False,  # No RoPE for cross-attention
        )
        self.norm2 = RMSNorm(embed_dim)

        # Feed-forward
        hidden_dim = embed_dim * ff_expansion
        self.ffn = SwiGLU(embed_dim, hidden_dim, dropout)
        self.norm3 = RMSNorm(embed_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Decoder input [batch, tgt_len, embed_dim]
            encoder_output: Encoder output [batch, src_len, embed_dim]
            tgt_mask: Target causal mask [batch, 1, tgt_len, tgt_len]
            src_mask: Source padding mask [batch, 1, 1, src_len]

        Returns:
            Output tensor [batch, tgt_len, embed_dim]
        """
        # Pre-norm masked self-attention
        residual = x
        x = self.norm1(x)
        x = self.self_attn(x, mask=tgt_mask, is_causal=True)
        x = residual + self.dropout(x)

        # Pre-norm cross-attention
        residual = x
        x = self.norm2(x)
        x = self.cross_attn(x, context=encoder_output, mask=src_mask)
        x = residual + self.dropout(x)

        # Pre-norm FFN
        residual = x
        x = self.norm3(x)
        x = self.ffn(x)
        x = residual + self.dropout(x)

        return x
