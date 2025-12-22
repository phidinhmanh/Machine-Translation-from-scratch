import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, List
from dataclasses import dataclass

# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class HopeConfig:
    """Configuration for Hope Neural Learning Module"""
    src_vocab_size: int = 32000
    tgt_vocab_size: int = 32000
    d_model: int = 512
    num_encoder_layers: int = 6
    num_decoder_layers: int = 6
    num_heads: int = 8
    d_key: int = 64
    d_value: int = 64
    cms_levels: int = 4           # Số level trong Continuum Memory System
    chunk_size: int = 64          # Chunk size cho parallel training
    expansion_factor: int = 4     # MLP expansion
    max_seq_len: int = 512
    dropout: float = 0.1
    learning_rule: str = 'delta'  # 'hebbian', 'delta', 'omega'

# ============================================================================
# ASSOCIATIVE MEMORY MODULES (Section 3.1, Definition 1)
# ============================================================================

class AssociativeMemory(nn.Module):
    """
    Associative Memory: M(·) maps keys K to values V
    M* = argmin_M L(M(K); V)  -- Equation 6
    """
    def __init__(self, d_key: int, d_value: int, learning_rule: str = 'delta'):
        super().__init__()
        self.d_key = d_key
        self.d_value = d_value
        self.learning_rule = learning_rule
        
        # Matrix-valued memory M ∈ R^{d_v × d_k}
        self.M = nn.Parameter(torch.zeros(d_value, d_key))
        self._init_memory()
        
    def _init_memory(self):
        nn.init.xavier_uniform_(self.M)
        
    def forward(self, query: torch.Tensor) -> torch.Tensor:
        """Retrieval: y = M @ q"""
        return F.linear(query, self.M)
    
    def compute_update(self, key: torch.Tensor, value: torch.Tensor, 
                       eta: float = 1.0, alpha: float = 1.0) -> torch.Tensor:
        """
        Compute memory update based on learning rule
        
        Hebbian (Eq 64): M_t = α*M_{t-1} + η*v*k^T
        Delta (Eq 65): M_t = (I - η*k*k^T)*M_{t-1} + η*v*k^T
        """
        # key: (batch, d_key), value: (batch, d_value)
        outer_product = torch.einsum('bi,bj->ij', value, key) / key.size(0)
        
        if self.learning_rule == 'hebbian':
            # Equation 64
            return alpha * self.M + eta * outer_product
        elif self.learning_rule == 'delta':
            # Equation 65 - Delta rule với better memory management
            kk = torch.einsum('bi,bj->ij', key, key) / key.size(0)
            decay = torch.eye(self.d_key, device=key.device) - eta * kk
            return alpha * self.M @ decay + eta * outer_product
        else:
            raise ValueError(f"Unknown learning rule: {self.learning_rule}")

# ============================================================================
# DEEP MEMORY MODULE (Section 8.1, Equation 89)
# ============================================================================

class DeepMemory(nn.Module):
    """
    Deep Memory Module: M(·) = (·) + W1*σ(W2*(·))
    Equation 89 in the paper
    """
    def __init__(self, d_model: int, expansion_factor: int = 4):
        super().__init__()
        d_inner = d_model * expansion_factor
        
        self.W2 = nn.Linear(d_model, d_inner, bias=False)
        self.W1 = nn.Linear(d_inner, d_model, bias=False)
        self.activation = nn.SiLU()
        
        self._init_weights()
        
    def _init_weights(self):
        nn.init.xavier_uniform_(self.W1.weight)
        nn.init.xavier_uniform_(self.W2.weight)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.W1(self.activation(self.W2(x)))

# ============================================================================
# SELF-REFERENTIAL TITANS (Section 8.1)
# ============================================================================

class SelfReferentialMemory(nn.Module):
    """
    Self-Referential Memory (Section 8.1)
    Memory generates its own values: v̂_{□,t} = M_{□,t-1}(v_t)
    
    This implements Equations 83-88
    """
    def __init__(self, d_model: int, d_key: int, d_value: int, 
                 chunk_size: int = 64, learning_rule: str = 'delta'):
        super().__init__()
        self.d_model = d_model
        self.d_key = d_key
        self.d_value = d_value
        self.chunk_size = chunk_size
        self.learning_rule = learning_rule
        
        # Memory modules for projections (Equation 83)
        self.M_k = DeepMemory(d_model)      # Key memory
        self.M_v = DeepMemory(d_model)      # Value memory  
        self.M_eta = DeepMemory(d_model)    # Learning rate memory
        self.M_alpha = DeepMemory(d_model)  # Decay gate memory
        
        # Query projection (static, not adaptive)
        self.W_q = nn.Linear(d_model, d_key, bias=False)
        
        # Projection layers
        self.proj_k = nn.Linear(d_model, d_key, bias=False)
        self.proj_v = nn.Linear(d_model, d_value, bias=False)
        self.proj_eta = nn.Linear(d_model, 1, bias=False)
        self.proj_alpha = nn.Linear(d_model, 1, bias=False)
        
        # Main memory state (matrix-valued: d_value × d_key)
        self.register_buffer('M_memory_init', torch.zeros(d_value, d_key))
        nn.init.xavier_uniform_(self.M_memory_init)
        
    def reset_memory(self, batch_size: int, device: torch.device):
        """Reset memory state for new sequence"""
        # M_memory: (batch, d_value, d_key)
        self.M_memory = self.M_memory_init.unsqueeze(0).expand(batch_size, -1, -1).clone()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, d_model)
        Returns: (batch, seq_len, d_value)
        """
        batch_size, seq_len, _ = x.shape
        device = x.device
        
        if not hasattr(self, 'M_memory') or self.M_memory is None:
            self.reset_memory(batch_size, device)
            
        outputs = []
        num_chunks = (seq_len + self.chunk_size - 1) // self.chunk_size
        
        for chunk_idx in range(num_chunks):
            start = chunk_idx * self.chunk_size
            end = min(start + self.chunk_size, seq_len)
            x_chunk = x[:, start:end, :]
            
            # Generate projections from adaptive memories (Equation 83)
            k = self.proj_k(self.M_k(x_chunk))          # (batch, chunk, d_key)
            v = self.proj_v(self.M_v(x_chunk))          # (batch, chunk, d_value)
            q = self.W_q(x_chunk)                        # (batch, chunk, d_key)
            eta = torch.sigmoid(self.proj_eta(self.M_eta(x_chunk)))    # (batch, chunk, 1)
            alpha = torch.sigmoid(self.proj_alpha(self.M_alpha(x_chunk)))  # (batch, chunk, 1)
            
            # L2 normalize keys and queries
            k = F.normalize(k, p=2, dim=-1)
            q = F.normalize(q, p=2, dim=-1)
            
            # Process each token in chunk
            chunk_outputs = []
            for t in range(end - start):
                k_t = k[:, t, :]      # (batch, d_key)
                v_t = v[:, t, :]      # (batch, d_value)
                q_t = q[:, t, :]      # (batch, d_key)
                eta_t = eta[:, t, :]  # (batch, 1)
                alpha_t = alpha[:, t, :]  # (batch, 1)
                
                # Retrieve from memory: y_t = M @ q_t (Equation 82)
                y_t = torch.bmm(self.M_memory, q_t.unsqueeze(-1)).squeeze(-1)
                chunk_outputs.append(y_t)
                
                # Self-referential value generation (Equation 84)
                # v̂_t = M_{memory}(v_t) - simplified to use current memory
                v_hat_t = torch.bmm(self.M_memory, k_t.unsqueeze(-1)).squeeze(-1)
                
                # Update memory using DGD (Equation 88)
                # M_t = M_{t-1}(α*I - η*k*k^T) - η*∇L
                self._update_memory(k_t, v_t, v_hat_t, eta_t, alpha_t)
                
            chunk_outputs = torch.stack(chunk_outputs, dim=1)
            outputs.append(chunk_outputs)
            
        return torch.cat(outputs, dim=1)
    
    def _update_memory(self, k: torch.Tensor, v: torch.Tensor, 
                       v_hat: torch.Tensor, eta: torch.Tensor, alpha: torch.Tensor):
        """
        Delta Gradient Descent update (Equation 88)
        M_t = M_{t-1}(α*I - η*k*k^T) - η*(M*k - v̂)*k^T
        """
        batch_size = k.size(0)
        
        # k*k^T: (batch, d_key, d_key)
        kk = torch.bmm(k.unsqueeze(-1), k.unsqueeze(-2))
        
        # Decay term: α*I - η*k*k^T
        I = torch.eye(self.d_key, device=k.device).unsqueeze(0)
        decay = alpha.unsqueeze(-1) * I - eta.unsqueeze(-1) * kk
        
        # Prediction error: M*k - v̂
        pred = torch.bmm(self.M_memory, k.unsqueeze(-1)).squeeze(-1)
        error = pred - v_hat
        
        # Gradient update: η*(error)*k^T
        update = eta * torch.bmm(error.unsqueeze(-1), k.unsqueeze(-2))
        
        # Apply update
        self.M_memory = torch.bmm(self.M_memory, decay) - update

# ============================================================================
# CONTINUUM MEMORY SYSTEM (Section 7.1)
# ============================================================================

class ContinuumMemorySystem(nn.Module):
    """
    Continuum Memory System (CMS) - Section 7.1
    Chain of MLP blocks with different update frequencies
    
    y_t = MLP^{f_k}(MLP^{f_{k-1}}(...MLP^{f_1}(o_t)))  -- Equation 70
    """
    def __init__(self, d_model: int, num_levels: int = 4, 
                 base_chunk_size: int = 16, expansion_factor: int = 4):
        super().__init__()
        self.d_model = d_model
        self.num_levels = num_levels
        self.base_chunk_size = base_chunk_size
        
        # MLP blocks for each frequency level
        self.mlp_blocks = nn.ModuleList()
        for level in range(num_levels):
            self.mlp_blocks.append(
                nn.Sequential(
                    nn.Linear(d_model, d_model * expansion_factor),
                    nn.SiLU(),
                    nn.Linear(d_model * expansion_factor, d_model),
                    nn.Dropout(0.1)
                )
            )
            
        # Chunk sizes: C^{(l)} = max_C / f_l (higher level = larger chunk = lower frequency)
        self.chunk_sizes = [base_chunk_size * (2 ** i) for i in range(num_levels)]
        
        # Learnable learning rates for each level
        self.learning_rates = nn.ParameterList([
            nn.Parameter(torch.tensor(0.01 / (i + 1))) for i in range(num_levels)
        ])
        
        # Store accumulated gradients for each level
        self.grad_accumulators = [None] * num_levels
        self.step_counters = [0] * num_levels
        
    def forward(self, x: torch.Tensor, step: int = 0) -> torch.Tensor:
        """
        Forward pass through CMS
        x: (batch, seq_len, d_model)
        """
        output = x
        
        for level in range(self.num_levels):
            residual = output
            output = self.mlp_blocks[level](output) + residual
            
        return output
    
    def get_update_mask(self, step: int) -> List[bool]:
        """Determine which levels should update at current step (Equation 71)"""
        return [step % self.chunk_sizes[level] == 0 for level in range(self.num_levels)]

# ============================================================================  
# HOPE BLOCK (Section 8.3)
# ============================================================================

class HopeBlock(nn.Module):
    """
    Hope Block - Combines Self-Referential Titans with CMS
    Section 8.3, Equations 94-97
    """
    def __init__(self, config: HopeConfig):
        super().__init__()
        self.config = config
        d_model = config.d_model
        num_heads = config.num_heads
        d_head = d_model // num_heads
        
        # Pre-normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Multi-head Self-Referential Memory
        self.memories = nn.ModuleList([
            SelfReferentialMemory(
                d_model, 
                config.d_key, 
                config.d_value,
                config.chunk_size,
                config.learning_rule
            ) for _ in range(num_heads)
        ])
        
        # Output projection
        self.out_proj = nn.Linear(config.d_value * num_heads, d_model, bias=False)
        
        # Local convolution (mentioned in Section 8.3)
        self.local_conv = nn.Conv1d(
            d_model, d_model, kernel_size=4, padding=2, groups=d_model
        )
        
        # Continuum Memory System
        self.cms = ContinuumMemorySystem(
            d_model, 
            config.cms_levels, 
            config.chunk_size // 4,
            config.expansion_factor
        )
        
        # Gating mechanism
        self.gate = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Sigmoid()
        )
        
        self.dropout = nn.Dropout(config.dropout)
        
    def reset_memory(self, batch_size: int, device: torch.device):
        for mem in self.memories:
            mem.reset_memory(batch_size, device)
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, d_model)
        """
        batch_size, seq_len, d_model = x.shape
        
        # Local convolution for short-range mixing
        x_conv = self.local_conv(x.transpose(1, 2)).transpose(1, 2)[:, :seq_len, :]
        x = x + self.dropout(x_conv)
        
        # Self-Referential Memory (Equations 94-96)
        x_normed = self.norm1(x)
        
        head_outputs = []
        for mem in self.memories:
            head_out = mem(x_normed)
            head_outputs.append(head_out)
            
        # Concat heads and project
        o = torch.cat(head_outputs, dim=-1)
        o = self.out_proj(o)
        
        # Gated residual
        gate = self.gate(x)
        x = x + gate * self.dropout(o)
        
        # Continuum Memory System (Equation 97)
        x_normed = self.norm2(x)
        cms_out = self.cms(x_normed)
        x = x + self.dropout(cms_out)
        
        return x

# ============================================================================
# HOPE-ATTENTION BLOCK (Alternative with Softmax Attention)
# ============================================================================

class HopeAttentionBlock(nn.Module):
    """
    Hope-Attention: Softmax attention + CMS
    Used when we want non-parametric solution (Equation 62)
    """
    def __init__(self, config: HopeConfig):
        super().__init__()
        d_model = config.d_model
        num_heads = config.num_heads
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            d_model, num_heads, 
            dropout=config.dropout, 
            batch_first=True
        )
        
        # Local convolution
        self.local_conv = nn.Conv1d(
            d_model, d_model, kernel_size=4, padding=2, groups=d_model
        )
        
        # CMS
        self.cms = ContinuumMemorySystem(
            d_model,
            config.cms_levels,
            config.chunk_size // 4,
            config.expansion_factor
        )
        
        self.dropout = nn.Dropout(config.dropout)
        
    def forward(self, x: torch.Tensor, 
                attn_mask: Optional[torch.Tensor] = None,
                key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        
        # Local conv
        x_conv = self.local_conv(x.transpose(1, 2)).transpose(1, 2)[:, :seq_len, :]
        x = x + self.dropout(x_conv)
        
        # Self-attention
        x_normed = self.norm1(x)
        attn_out, _ = self.attention(
            x_normed, x_normed, x_normed,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask
        )
        x = x + self.dropout(attn_out)
        
        # CMS
        x_normed = self.norm2(x)
        cms_out = self.cms(x_normed)
        x = x + self.dropout(cms_out)
        
        return x

# ============================================================================
# ENCODER & DECODER
# ============================================================================

class HopeEncoder(nn.Module):
    """Encoder with Hope blocks"""
    def __init__(self, config: HopeConfig, use_attention: bool = True):
        super().__init__()
        self.layers = nn.ModuleList([
            HopeAttentionBlock(config) if use_attention else HopeBlock(config)
            for _ in range(config.num_encoder_layers)
        ])
        self.norm = nn.LayerNorm(config.d_model)
        
    def forward(self, x: torch.Tensor, 
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        for layer in self.layers:
            if isinstance(layer, HopeAttentionBlock):
                x = layer(x, key_padding_mask=mask)
            else:
                x = layer(x)
        return self.norm(x)

class HopeDecoder(nn.Module):
    """Decoder with Hope blocks and cross-attention"""
    def __init__(self, config: HopeConfig):
        super().__init__()
        d_model = config.d_model
        
        self.layers = nn.ModuleList()
        for _ in range(config.num_decoder_layers):
            self.layers.append(nn.ModuleDict({
                'self_attn': HopeAttentionBlock(config),
                'cross_attn_norm': nn.LayerNorm(d_model),
                'cross_attn': nn.MultiheadAttention(
                    d_model, config.num_heads,
                    dropout=config.dropout, batch_first=True
                ),
                'cross_ffn': nn.Sequential(
                    nn.Linear(d_model, d_model),
                    nn.Dropout(config.dropout)
                )
            }))
            
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x: torch.Tensor, encoder_out: torch.Tensor,
                tgt_mask: Optional[torch.Tensor] = None,
                src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        for layer in self.layers:
            # Self-attention with causal mask
            x = layer['self_attn'](x, attn_mask=tgt_mask)
            
            # Cross-attention
            x_normed = layer['cross_attn_norm'](x)
            cross_out, _ = layer['cross_attn'](
                x_normed, encoder_out, encoder_out,
                key_padding_mask=src_key_padding_mask
            )
            x = x + layer['cross_ffn'](cross_out)
            
        return self.norm(x)

# ============================================================================
# POSITIONAL ENCODING
# ============================================================================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

# ============================================================================
# COMPLETE HOPE TRANSLATOR
# ============================================================================

class HopeTranslator(nn.Module):
    """
    Complete Machine Translation Model using Hope Architecture
    Implements Nested Learning principles from the paper
    """
    def __init__(self, config: HopeConfig):
        super().__init__()
        self.config = config
        
        # Embeddings
        self.src_embedding = nn.Embedding(config.src_vocab_size, config.d_model)
        self.tgt_embedding = nn.Embedding(config.tgt_vocab_size, config.d_model)
        self.pos_encoding = PositionalEncoding(
            config.d_model, config.max_seq_len, config.dropout
        )
        
        # Encoder and Decoder
        self.encoder = HopeEncoder(config, use_attention=True)
        self.decoder = HopeDecoder(config)
        
        # Output projection (with weight tying)
        self.output_proj = nn.Linear(config.d_model, config.tgt_vocab_size, bias=False)
        self.output_proj.weight = self.tgt_embedding.weight
        
        self._init_weights()
        
    def _init_weights(self):
        for name, p in self.named_parameters():
            if 'weight' in name and p.dim() > 1:
                nn.init.xavier_uniform_(p)
            elif 'bias' in name:
                nn.init.zeros_(p)
                
    def make_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Create causal attention mask"""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        return mask.bool()
    
    def forward(self, src: torch.Tensor, tgt: torch.Tensor,
                src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        src: (batch, src_len) - source token IDs
        tgt: (batch, tgt_len) - target token IDs  
        """
        # Embeddings
        src_emb = self.pos_encoding(
            self.src_embedding(src) * math.sqrt(self.config.d_model)
        )
        tgt_emb = self.pos_encoding(
            self.tgt_embedding(tgt) * math.sqrt(self.config.d_model)
        )
        
        # Causal mask for decoder
        tgt_mask = self.make_causal_mask(tgt.size(1), tgt.device)
        
        # Encode
        encoder_out = self.encoder(src_emb, mask=src_key_padding_mask)
        
        # Decode
        decoder_out = self.decoder(
            tgt_emb, encoder_out,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_key_padding_mask
        )
        
        # Output logits
        logits = self.output_proj(decoder_out)
        
        return logits
    
    @torch.no_grad()
    def generate(self, src: torch.Tensor, max_len: int = 100,
                 sos_id: int = 1, eos_id: int = 2) -> torch.Tensor:
        """Autoregressive generation"""
        self.eval()
        batch_size = src.size(0)
        device = src.device
        
        # Encode
        src_emb = self.pos_encoding(
            self.src_embedding(src) * math.sqrt(self.config.d_model)
        )
        encoder_out = self.encoder(src_emb)
        
        # Initialize with SOS
        tgt = torch.full((batch_size, 1), sos_id, dtype=torch.long, device=device)
        
        for _ in range(max_len - 1):
            tgt_emb = self.pos_encoding(
                self.tgt_embedding(tgt) * math.sqrt(self.config.d_model)
            )
            tgt_mask = self.make_causal_mask(tgt.size(1), device)
            
            decoder_out = self.decoder(tgt_emb, encoder_out, tgt_mask=tgt_mask)
            logits = self.output_proj(decoder_out[:, -1:])
            next_token = logits.argmax(dim=-1)
            
            tgt = torch.cat([tgt, next_token], dim=1)
            
            if (next_token == eos_id).all():
                break
                
        return tgt

# ============================================================================
# M3 OPTIMIZER (Section 7.2, Algorithm 1)
# ============================================================================

class M3Optimizer(torch.optim.Optimizer):
    """
    Multi-scale Momentum Muon (M3) Optimizer
    Implements CMS principles for optimization
    """
    def __init__(self, params, lr: float = 1e-3, 
                 beta1: float = 0.9, beta2: float = 0.999, beta3: float = 0.95,
                 alpha: float = 0.1, eps: float = 1e-8, 
                 frequency: int = 10, ns_steps: int = 5):
        defaults = dict(lr=lr, beta1=beta1, beta2=beta2, beta3=beta3,
                       alpha=alpha, eps=eps, frequency=frequency, ns_steps=ns_steps)
        super().__init__(params, defaults)
        
    def newton_schulz(self, M: torch.Tensor, steps: int = 5) -> torch.Tensor:
        """Newton-Schulz orthogonalization (Equation 44)"""
        if M.dim() < 2:
            return M
            
        # Polynomial coefficients
        a, b, c = 3.4445, -4.7750, 2.0315
        
        X = M
        for _ in range(steps):
            X = a * X + b * X @ X.T @ X + c * (X @ X.T @ X @ X.T @ X)
            
        return X
    
    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
                
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                    
                grad = p.grad
                state = self.state[p]
                
                # Initialize state
                if len(state) == 0:
                    state['step'] = 0
                    state['m1'] = torch.zeros_like(p)  # Fast momentum
                    state['m2'] = torch.zeros_like(p)  # Slow momentum
                    state['v'] = torch.zeros_like(p)   # Second moment
                    state['grad_sum'] = torch.zeros_like(p)  # For chunked slow momentum
                    
                m1, m2, v = state['m1'], state['m2'], state['v']
                beta1, beta2, beta3 = group['beta1'], group['beta2'], group['beta3']
                alpha = group['alpha']
                
                state['step'] += 1
                step = state['step']
                
                # Fast momentum (M1)
                m1.mul_(beta1).add_(grad, alpha=1 - beta1)
                
                # Second moment (V)
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                
                # Accumulate gradients for slow momentum
                state['grad_sum'].add_(grad)
                
                # Update slow momentum at lower frequency (Equation 75)
                if step % group['frequency'] == 0:
                    m2.mul_(beta3).add_(state['grad_sum'], alpha=1 - beta3)
                    state['grad_sum'].zero_()
                    
                # Apply Newton-Schulz
                o1 = self.newton_schulz(m1, group['ns_steps'])
                o2 = self.newton_schulz(m2, group['ns_steps'])
                
                # Bias correction
                bias_correction1 = 1 - beta1 ** step
                bias_correction2 = 1 - beta2 ** step
                
                # Update (Algorithm 1, line 10)
                denom = (v.sqrt() / math.sqrt(bias_correction2)).add_(group['eps'])
                step_size = group['lr'] / bias_correction1
                
                p.addcdiv_(o1 + alpha * o2, denom, value=-step_size)
                
        return loss

# ============================================================================
# TRAINING LOOP
# ============================================================================

def train_step(model: HopeTranslator, optimizer: torch.optim.Optimizer,
               criterion: nn.Module, src: torch.Tensor, tgt: torch.Tensor) -> float:
    """Single training step"""
    model.train()
    optimizer.zero_grad()
    
    # Shift target for teacher forcing
    tgt_input = tgt[:, :-1]
    tgt_output = tgt[:, 1:]
    
    # Forward
    logits = model(src, tgt_input)
    
    # Loss
    loss = criterion(
        logits.reshape(-1, logits.size(-1)),
        tgt_output.reshape(-1)
    )
    
    # Backward
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    
    return loss.item()

# ============================================================================
# USAGE EXAMPLE
# ============================================================================

if __name__ == "__main__":
    # Configuration
    config = HopeConfig(
        src_vocab_size=32000,
        tgt_vocab_size=32000,
        d_model=512,
        num_encoder_layers=6,
        num_decoder_layers=6,
        num_heads=8,
        cms_levels=4,
        chunk_size=64,
        dropout=0.1,
        learning_rule='delta'
    )
    
    # Create model
    model = HopeTranslator(config)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # M3 Optimizer
    optimizer = M3Optimizer(model.parameters(), lr=1e-4, alpha=0.1, frequency=10)
    
    # Loss function
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # Dummy batch
    batch_size = 4
    src = torch.randint(1, config.src_vocab_size, (batch_size, 64)).to(device)
    tgt = torch.randint(1, config.tgt_vocab_size, (batch_size, 48)).to(device)
    
    # Training step
    loss = train_step(model, optimizer, criterion, src, tgt)
    print(f"Training loss: {loss:.4f}")
    
    # Generation
    model.eval()
    generated = model.generate(src[:1], max_len=50)
    print(f"Generated sequence shape: {generated.shape}")