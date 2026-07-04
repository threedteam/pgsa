import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticPrototypeRegularization(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.proto_self_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=False)
        self.proto_norm1 = nn.LayerNorm(hidden_dim)
        self.proto_norm2 = nn.LayerNorm(hidden_dim)
        self.proto_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )
        self.temporal_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.semantic_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, K_sem: torch.Tensor, H_aligned: torch.Tensor):
        proto_input = K_sem.unsqueeze(1)
        proto_attn_out, _ = self.proto_self_attn(proto_input, proto_input, proto_input)
        proto_out = self.proto_norm1(proto_input + proto_attn_out)
        proto_ffn_out = self.proto_ffn(proto_out)
        proto_out = self.proto_norm2(proto_out + proto_ffn_out)
        z_sem = proto_out.squeeze(1).mean(dim=0)

        z_aligned = H_aligned.mean(dim=1).mean(dim=0)
        z_aligned = self.temporal_proj(z_aligned)
        z_sem = self.semantic_proj(z_sem)

        L_sem = F.mse_loss(z_aligned, z_sem)
        return L_sem


class OutputConsistencyRegularization(nn.Module):
    def __init__(self, llm_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.1):
        super().__init__()
        self.prompt_proj = nn.Linear(llm_dim, hidden_dim)
        self.prompt_norm1 = nn.LayerNorm(hidden_dim)
        self.prompt_norm2 = nn.LayerNorm(hidden_dim)
        self.prompt_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )
        self.semantic_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, prompt_emb: torch.Tensor, logits_main: torch.Tensor):
        sem_features = self.prompt_proj(prompt_emb)
        sem_features = self.prompt_norm1(sem_features)
        sem_features = sem_features + self.prompt_ffn(sem_features)
        sem_features = self.prompt_norm2(sem_features)
        prompt_pooled = sem_features.squeeze(1)

        logits_cons = self.semantic_classifier(prompt_pooled)

        L_cons = F.kl_div(
            F.log_softmax(logits_main, dim=-1),
            F.softmax(logits_cons, dim=-1),
            reduction='batchmean',
        )
        return L_cons
