import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.base_scale = math.sqrt(self.head_dim)

        self.W_Q = nn.Linear(hidden_dim, hidden_dim)
        self.W_K = nn.Linear(hidden_dim, hidden_dim)
        self.W_V = nn.Linear(hidden_dim, hidden_dim)
        self.W_O = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

        self.log_tau = nn.Parameter(torch.zeros(num_heads))

    def forward(self, query, key, value):
        B, N_P, _ = query.shape
        K = key.size(0)

        Q = self.W_Q(query)
        K_t = self.W_K(key)
        V = self.W_V(value)

        Q = Q.reshape(B, N_P, self.num_heads, self.head_dim).transpose(1, 2)
        K_t = K_t.reshape(K, self.num_heads, self.head_dim).permute(1, 0, 2)
        V = V.reshape(K, self.num_heads, self.head_dim).permute(1, 0, 2)

        K_t = K_t.unsqueeze(0).expand(B, -1, -1, -1)
        V = V.unsqueeze(0).expand(B, -1, -1, -1)

        tau = torch.exp(torch.clamp(self.log_tau, min=-2.0, max=2.0))
        scale = self.base_scale * tau.view(1, self.num_heads, 1, 1)
        attn_scores = torch.matmul(Q, K_t.transpose(-2, -1)) / scale

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).reshape(B, N_P, self.hidden_dim)

        return self.W_O(attn_output), attn_weights


class SemanticAlignmentModule(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.cross_attention = CrossModalAttention(hidden_dim, num_heads, dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, Q_cnn: torch.Tensor, K_sem: torch.Tensor, V_sem: torch.Tensor):
        H_sem, attn_weights = self.cross_attention(Q_cnn, K_sem, V_sem)
        H_aligned = self.norm1(Q_cnn + H_sem)
        ffn_output = self.ffn(H_aligned)
        H_aligned = self.norm2(H_aligned + ffn_output)
        return H_aligned, attn_weights
