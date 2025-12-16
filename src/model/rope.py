"""
Rotary Position Encoding (RoPE) Implementation

RoPE encodes position information by rotating the query and key vectors
in the attention mechanism. This provides relative position awareness
and better extrapolation to longer sequences.

Reference: RoFormer paper - https://arxiv.org/abs/2104.09864
"""

import torch
import torch.nn as nn
from typing import Tuple


def precompute_freqs_cis(
    dim: int,
    max_len: int,
    theta: float = 10000.0,
    device: torch.device = None,
) -> torch.Tensor:
    """
    Precompute the frequency tensor for complex exponentials (cis)
    with given dimensions and maximum sequence length.

    Args:
        dim: Dimension of the embeddings (must be even)
        max_len: Maximum sequence length
        theta: Base for the frequency computation
        device: Device to create tensor on

    Returns:
        freqs_cis: Complex tensor of shape [max_len, dim//2]
    """
    assert dim % 2 == 0, "Dimension must be even for RoPE"

    # Compute frequency bands: theta_i = 1 / (theta^(2i/dim))
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))

    # Create position indices
    t = torch.arange(max_len, device=device)

    # Outer product: [max_len, dim//2]
    freqs = torch.outer(t, freqs)

    # Convert to complex: e^(i * theta) = cos(theta) + i*sin(theta)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)

    return freqs_cis


def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """
    Reshape frequency tensor for broadcasting with input tensor.

    Args:
        freqs_cis: [seq_len, dim//2] complex tensor
        x: [batch, num_heads, seq_len, head_dim] tensor

    Returns:
        Reshaped freqs_cis for broadcasting
    """
    ndim = x.ndim
    assert ndim >= 2

    # freqs_cis shape: [seq_len, dim//2] -> [1, 1, seq_len, dim//2]
    shape = [1] * (ndim - 2) + [freqs_cis.shape[0], freqs_cis.shape[1]]
    return freqs_cis.view(*shape)


def apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary embeddings to query and key tensors.

    Args:
        q: Query tensor [batch, num_heads, seq_len, head_dim]
        k: Key tensor [batch, num_heads, seq_len, head_dim]
        freqs_cis: Precomputed frequency tensor [seq_len, head_dim//2]

    Returns:
        Tuple of rotated (q, k) tensors with same shape as input
    """
    # Reshape to view as complex pairs: [..., head_dim] -> [..., head_dim//2, 2]
    q_reshaped = q.float().reshape(*q.shape[:-1], -1, 2)
    k_reshaped = k.float().reshape(*k.shape[:-1], -1, 2)

    # Convert to complex: [batch, heads, seq, head_dim//2]
    q_complex = torch.view_as_complex(q_reshaped)
    k_complex = torch.view_as_complex(k_reshaped)

    # Reshape freqs for broadcasting
    freqs_cis = reshape_for_broadcast(freqs_cis, q_complex)

    # Apply rotation by complex multiplication
    q_rotated = q_complex * freqs_cis
    k_rotated = k_complex * freqs_cis

    # Convert back to real: [..., head_dim//2] -> [..., head_dim]
    q_out = torch.view_as_real(q_rotated).flatten(-2)
    k_out = torch.view_as_real(k_rotated).flatten(-2)

    return q_out.type_as(q), k_out.type_as(k)


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding module.

    Precomputes and caches the frequency tensor for efficiency.
    """

    def __init__(
        self,
        dim: int,
        max_len: int = 2048,
        theta: float = 10000.0,
    ):
        """
        Args:
            dim: Head dimension (must be even)
            max_len: Maximum sequence length to precompute
            theta: Base for frequency computation
        """
        super().__init__()
        self.dim = dim
        self.max_len = max_len
        self.theta = theta

        # Precompute and register as buffer (not a parameter)
        freqs_cis = precompute_freqs_cis(dim, max_len, theta)
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        seq_len: int,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply rotary embeddings to query and key.

        Args:
            q: Query tensor [batch, num_heads, seq_len, head_dim]
            k: Key tensor [batch, num_heads, seq_len, head_dim]
            seq_len: Current sequence length
            start_pos: Starting position (for incremental decoding)

        Returns:
            Rotated (q, k) tuple
        """
        # Get the relevant slice of precomputed frequencies
        freqs_cis = self.freqs_cis[start_pos : start_pos + seq_len]

        return apply_rotary_emb(q, k, freqs_cis)

    def extend_if_needed(self, seq_len: int, device: torch.device):
        """Extend the precomputed frequencies if needed."""
        if seq_len > self.max_len:
            self.max_len = seq_len
            freqs_cis = precompute_freqs_cis(self.dim, seq_len, self.theta, device)
            self.register_buffer("freqs_cis", freqs_cis, persistent=False)
