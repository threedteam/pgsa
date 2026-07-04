import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from .layers.temporal_extractor import TemporalFeatureExtractor
from .layers.cross_attention import SemanticAlignmentModule
from .layers.classification_head import ClassificationHead
from .layers.regularization import SemanticPrototypeRegularization, OutputConsistencyRegularization
from .layers.prompt_encoder import SensorStatisticsCalculator, PromptEncoder


class PGSAModel(nn.Module):
    def __init__(
        self,
        input_dim: int = 22,
        hidden_dim: int = 256,
        num_classes: int = 2,
        num_heads: int = 4,
        patch_length: int = 32,
        stride: int = 8,
        kernel_size: int = 3,
        num_patch_conv_blocks: int = 2,
        patch_conv_dropout: float = 0.1,
        wavelet_name: str = 'db4',
        wavelet_level: int = 3,
        dropout: float = 0.1,
        prototype_embeddings_path: str = None,
        llm_type: str = 'gpt2',
        freeze_llm: bool = True,
        max_prompt_length: int = 1024,
        lambda_sem: float = 0.05,
        lambda_cons: float = 0.05,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lambda_sem = lambda_sem
        self.lambda_cons = lambda_cons

        data = np.load(prototype_embeddings_path, allow_pickle=True)
        embeddings_list, labels = [], []
        for key in data.files:
            if key.startswith("emb_"):
                labels.append(key[4:])
                embeddings_list.append(data[key])
        embeddings_np = np.stack(embeddings_list, axis=0)
        sorted_indices = np.argsort(labels)
        embeddings_np = embeddings_np[sorted_indices]
        S = torch.from_numpy(embeddings_np).float()
        self.semantic_dim = S.shape[1]

        self.S = nn.Parameter(S.T.clone(), requires_grad=False)
        self.W_k = nn.Linear(self.semantic_dim, hidden_dim, bias=False)
        self.W_v = nn.Linear(self.semantic_dim, hidden_dim, bias=False)

        self.sensor_stats_calc = SensorStatisticsCalculator()

        self.feature_extractor = TemporalFeatureExtractor(
            input_dim=input_dim, hidden_dim=hidden_dim,
            patch_length=patch_length, stride=stride,
            kernel_size=kernel_size,
            num_patch_conv_blocks=num_patch_conv_blocks,
            patch_conv_dropout=patch_conv_dropout,
            wavelet_name=wavelet_name, wavelet_level=wavelet_level,
        )

        self.semantic_alignment = SemanticAlignmentModule(
            hidden_dim=hidden_dim, num_heads=num_heads, dropout=dropout,
        )

        self.sem_reg = SemanticPrototypeRegularization(
            hidden_dim=hidden_dim, num_heads=num_heads, dropout=dropout,
        )

        _LLM_DIMS = {"gpt2": 768, "gpt2-medium": 1024, "gpt2-large": 1280, "gpt2-xl": 1600}
        llm_dim = _LLM_DIMS.get(llm_type, 768)

        self.cons_reg = OutputConsistencyRegularization(
            llm_dim=llm_dim, hidden_dim=hidden_dim, num_classes=num_classes, dropout=dropout,
        )

        self.classifier = ClassificationHead(
            hidden_dim=hidden_dim, num_classes=num_classes, dropout=dropout,
        )

        self.prompt_encoder = PromptEncoder(
            llm_type=llm_type, freeze_llm=freeze_llm, max_prompt_length=max_prompt_length,
        )

        self.class_weight = nn.Parameter(torch.tensor([1.0, 3.0]), requires_grad=False)

    def forward(self, x, clinical_data=None):
        sensor_stats = self.sensor_stats_calc(x)

        Q_cnn = self.feature_extractor(x)

        S_T = self.S.T
        K_sem = self.W_k(S_T)
        V_sem = self.W_v(S_T)

        H_aligned, attn_weights = self.semantic_alignment(Q_cnn, K_sem, V_sem)

        L_sem = self.sem_reg(K_sem, H_aligned)

        prompt_emb = self.prompt_encoder(clinical_data, sensor_stats, x.device, batch_size=x.size(0))

        logits = self.classifier(H_aligned)

        L_cons = self.cons_reg(prompt_emb, logits)

        return {
            "logits": logits,
            "H_aligned": H_aligned,
            "Q_cnn": Q_cnn,
            "attn_weights": attn_weights,
            "L_sem": L_sem,
            "L_cons": L_cons,
        }

    def compute_loss(self, outputs, labels):
        logits = outputs["logits"]
        L_sem = outputs["L_sem"]
        L_cons = outputs["L_cons"]

        L_CE = F.cross_entropy(logits, labels, weight=self.class_weight)
        L_total = L_CE + self.lambda_sem * L_sem + self.lambda_cons * L_cons

        return L_total, {"L_CE": L_CE.item(), "L_sem": L_sem.item(), "L_cons": L_cons.item()}
