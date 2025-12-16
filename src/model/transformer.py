"""
Complete Transformer Model for Machine Translation

Encoder-Decoder architecture with:
- Rotary Position Encoding (RoPE)
- SwiGLU Feed-Forward Networks with SiLU
- RMSNorm normalization
- Weight tying between embedding and output projection
"""

import torch
import torch.nn as nn
import math
from typing import Optional

from .layers import TransformerEncoderBlock, TransformerDecoderBlock, RMSNorm


class Transformer(nn.Module):
    """
    Transformer model for sequence-to-sequence tasks like Machine Translation.

    Features:
    - Shared vocabulary embedding for encoder and decoder
    - RoPE position encoding in attention
    - SwiGLU FFN with SiLU activation
    - Pre-LayerNorm architecture
    - Weight tying (embedding = output projection)
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 6,
        ff_expansion: int = 4,
        dropout: float = 0.1,
        max_len: int = 512,
        pad_idx: int = 0,
    ):
        """
        Args:
            vocab_size: Size of the vocabulary
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            num_layers: Number of encoder/decoder layers
            ff_expansion: FFN hidden dim multiplier
            dropout: Dropout probability
            max_len: Maximum sequence length
            pad_idx: Padding token index
        """
        super().__init__()

        self.embed_dim = embed_dim
        self.pad_idx = pad_idx
        self.vocab_size = vocab_size

        # Token embedding (shared between encoder and decoder)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)

        # Scale factor for embedding
        self.embed_scale = math.sqrt(embed_dim)

        # Encoder layers
        self.encoder_layers = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    ff_expansion=ff_expansion,
                    dropout=dropout,
                    max_len=max_len,
                )
                for _ in range(num_layers)
            ]
        )
        self.encoder_norm = RMSNorm(embed_dim)

        # Decoder layers
        self.decoder_layers = nn.ModuleList(
            [
                TransformerDecoderBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    ff_expansion=ff_expansion,
                    dropout=dropout,
                    max_len=max_len,
                )
                for _ in range(num_layers)
            ]
        )
        self.decoder_norm = RMSNorm(embed_dim)

        # Output projection (tied with embedding)
        self.output_proj = nn.Linear(embed_dim, vocab_size, bias=False)
        self.output_proj.weight = self.embedding.weight  # Weight tying

        # Dropout
        self.dropout = nn.Dropout(dropout)

        self.init_method = "xavier_normal"  # or "kaiming", "small_normal"
        self.init_gain = 0.02  # Scaling factor for initialization

        # Additional: Track FFN layers for special initialization
        self._mark_ffn_layers()

        # Initialize weights
        self.apply(self._init_weights)

    def _mark_ffn_layers(self):
        """Mark FFN layers for special initialization."""
        for layer in self.encoder_layers:
            # Assuming your TransformerEncoderBlock has ffn attribute
            if hasattr(layer, "ffn"):
                for linear in layer.ffn.modules():
                    if isinstance(linear, nn.Linear):
                        linear.is_ffn = True

        for layer in self.decoder_layers:
            if hasattr(layer, "ffn"):
                for linear in layer.ffn.modules():
                    if isinstance(linear, nn.Linear):
                        linear.is_ffn = True

    def make_src_mask(self, src: torch.Tensor) -> torch.Tensor:
        """
        Create source padding mask.

        Args:
            src: Source tensor [batch, src_len]

        Returns:
            Mask tensor [batch, 1, 1, src_len] (1 = attend, 0 = mask)
        """
        mask = (src != self.pad_idx).unsqueeze(1).unsqueeze(2)
        return mask.to(src.device)

    def make_tgt_mask(self, tgt: torch.Tensor) -> torch.Tensor:
        """
        Create target causal + padding mask.

        Args:
            tgt: Target tensor [batch, tgt_len]

        Returns:
            Mask tensor [batch, 1, tgt_len, tgt_len]
        """
        batch_size, tgt_len = tgt.shape
        device = tgt.device

        # Padding mask: [batch, 1, 1, tgt_len]
        pad_mask = (tgt != self.pad_idx).unsqueeze(1).unsqueeze(2)

        # Causal mask: [1, 1, tgt_len, tgt_len]
        causal_mask = (
            torch.tril(torch.ones(tgt_len, tgt_len, dtype=torch.bool, device=device))
            .unsqueeze(0)
            .unsqueeze(0)
        )

        # Combine: [batch, 1, tgt_len, tgt_len]
        mask = pad_mask & causal_mask
        return mask

    def encode(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Encode source sequence.

        Args:
            src: Source tokens [batch, src_len]
            src_mask: Source padding mask

        Returns:
            Encoder output [batch, src_len, embed_dim]
        """
        # Embed and scale
        x = self.embedding(src) * self.embed_scale
        x = self.dropout(x)

        # Process through encoder layers
        for layer in self.encoder_layers:
            x = layer(x, src_mask=src_mask)

        # Final normalization
        x = self.encoder_norm(x)

        return x

    def decode(
        self,
        tgt: torch.Tensor,
        encoder_output: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Decode target sequence.

        Args:
            tgt: Target tokens [batch, tgt_len]
            encoder_output: Encoder output [batch, src_len, embed_dim]
            tgt_mask: Target causal + padding mask
            src_mask: Source padding mask

        Returns:
            Decoder output [batch, tgt_len, embed_dim]
        """
        # Embed and scale
        x = self.embedding(tgt) * self.embed_scale
        x = self.dropout(x)

        # Process through decoder layers
        for layer in self.decoder_layers:
            x = layer(x, encoder_output, tgt_mask=tgt_mask, src_mask=src_mask)

        # Final normalization
        x = self.decoder_norm(x)

        return x

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass for training.

        Args:
            src: Source tokens [batch, src_len]
            tgt: Target tokens [batch, tgt_len] (teacher forcing input)

        Returns:
            Logits [batch, tgt_len, vocab_size]
        """
        # Create masks
        src_mask = self.make_src_mask(src)
        tgt_mask = self.make_tgt_mask(tgt)

        # Encode
        encoder_output = self.encode(src, src_mask)

        # Decode
        decoder_output = self.decode(tgt, encoder_output, tgt_mask, src_mask)

        # Project to vocabulary
        logits = self.output_proj(decoder_output)

        return logits

    def _init_weights(self, module: nn.Module):
        """Initialize model weights with modern Transformer optimizations."""
        if isinstance(module, nn.Linear):
            # He/Kaiming initialization is better for ReLU/SiLU activations
            # Use smaller std for FFN layers to stabilize SwiGLU
            if hasattr(module, "is_ffn") and module.is_ffn:
                # FFN layers in SwiGLU benefit from smaller initialization
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
            else:
                # Standard attention/linear layers
                nn.init.xavier_normal_(module.weight, gain=0.02)

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            # Embeddings with slightly smaller std
            nn.init.normal_(module.weight, mean=0.0, std=0.015)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

        elif isinstance(module, (RMSNorm, nn.LayerNorm)):
            # Normalization layers: weights to 1, biases to 0
            nn.init.ones_(module.weight)
            if hasattr(module, "bias") and module.bias is not None:
                nn.init.zeros_(module.bias)

    @torch.no_grad()
    def generate(
        self,
        src: torch.Tensor,
        max_len: int = 128,
        bos_id: int = 2,
        eos_id: int = 3,
    ) -> torch.Tensor:
        """
        Greedy decoding for inference.

        Args:
            src: Source tokens [batch, src_len]
            max_len: Maximum generation length
            bos_id: Beginning of sequence token ID
            eos_id: End of sequence token ID

        Returns:
            Generated tokens [batch, gen_len]
        """
        self.eval()
        batch_size = src.shape[0]
        device = src.device

        # Encode source
        src_mask = self.make_src_mask(src)
        encoder_output = self.encode(src, src_mask)

        # Initialize with BOS
        generated = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=device)

        # Autoregressive generation
        for _ in range(max_len - 1):
            tgt_mask = self.make_tgt_mask(generated)
            decoder_output = self.decode(generated, encoder_output, tgt_mask, src_mask)

            # Get next token probabilities
            logits = self.output_proj(decoder_output[:, -1:])
            next_token = logits.argmax(dim=-1)

            # Append to generated
            generated = torch.cat([generated, next_token], dim=1)

            # Check if all sequences have generated EOS
            if (next_token == eos_id).all():
                break

        return generated
