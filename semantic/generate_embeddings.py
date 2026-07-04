import os
import json
from typing import List, Dict, Optional

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel

from .semantic_prototypes import (
    get_valid_prototypes,
    prototype_to_text,
    prototype_to_detailed_text,
    CompositePrototype,
    TREND_TIER,
    RATE_TIER,
    INTENSITY_TIER,
)

MODEL_CONFIGS = {
    'gpt2': {
        'model_name': 'openai-community/gpt2',
        'model_path': 'llm/gpt2',
        'embedding_dim': 768,
        'trust_remote_code': False,
        'dtype': torch.float32,
        'use_device_map': False,
    },
    'gpt2-medium': {
        'model_name': 'openai-community/gpt2-medium',
        'model_path': None,
        'embedding_dim': 1024,
        'trust_remote_code': False,
        'dtype': torch.float32,
        'use_device_map': False,
    },
    'gpt2-large': {
        'model_name': 'openai-community/gpt2-large',
        'model_path': None,
        'embedding_dim': 1280,
        'trust_remote_code': False,
        'dtype': torch.float32,
        'use_device_map': False,
    },
    'gpt2-xl': {
        'model_name': 'openai-community/gpt2-xl',
        'model_path': None,
        'embedding_dim': 1600,
        'trust_remote_code': False,
        'dtype': torch.float32,
        'use_device_map': False,
    },
}

DEFAULT_OUTPUT_ROOT = "./data/semantic_embeddings"


def load_model(model_type: str, model_path: Optional[str] = None) -> tuple:
    if model_type not in MODEL_CONFIGS:
        raise ValueError(f"Unsupported model_type '{model_type}'. Choose from: {list(MODEL_CONFIGS.keys())}")
    cfg = MODEL_CONFIGS[model_type]
    if model_path is None:
        model_path = cfg['model_path']
    if model_path is None:
        model_path = cfg['model_name']

    tokenizer_kwargs = dict(padding_side="left")
    if cfg['trust_remote_code']:
        tokenizer_kwargs['trust_remote_code'] = True
    tokenizer = AutoTokenizer.from_pretrained(model_path, **tokenizer_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = dict(dtype=cfg['dtype'])
    if cfg['trust_remote_code']:
        load_kwargs['trust_remote_code'] = True
    if cfg['use_device_map']:
        load_kwargs['device_map'] = "auto"
    model = AutoModel.from_pretrained(model_path, **load_kwargs)
    model.eval()

    return tokenizer, model, cfg


def generate_embedding(text: str, tokenizer, model, max_length: int = 512, device: Optional[torch.device] = None) -> np.ndarray:
    if device is None:
        device = model.device if hasattr(model, 'device') else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoded = tokenizer(text, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    encoded = {k: v.to(device) for k, v in encoded.items()}
    with torch.no_grad():
        outputs = model(**encoded)
        last_hidden = outputs.last_hidden_state
        embedding = last_hidden[:, -1, :]
    return embedding.cpu().numpy()[0]


def generate_prototype_embeddings(
    tokenizer, model, prototypes: List[CompositePrototype],
    language: str = "en", use_detailed: bool = True, batch_size: int = 1, show_progress: bool = False,
) -> Dict[str, np.ndarray]:
    embeddings = {}
    for proto in prototypes:
        if use_detailed:
            text = prototype_to_detailed_text(proto, language=language)
        else:
            text = prototype_to_text(proto, language=language)
        emb = generate_embedding(text, tokenizer, model)
        embeddings[proto.composite_label] = emb
    return embeddings


def generate_tier_embeddings(tokenizer, model, language: str = "en") -> Dict[str, np.ndarray]:
    embeddings = {"trend": {}, "rate": {}, "intensity": {}}
    for desc in TREND_TIER:
        text = desc.label if language == "en" else desc.chinese_name
        embeddings["trend"][desc.name] = generate_embedding(text, tokenizer, model)
    for desc in RATE_TIER:
        text = desc.label if language == "en" else desc.chinese_name
        embeddings["rate"][desc.name] = generate_embedding(text, tokenizer, model)
    for desc in INTENSITY_TIER:
        text = desc.label if language == "en" else desc.chinese_name
        embeddings["intensity"][desc.name] = generate_embedding(text, tokenizer, model)
    return embeddings


def save_embeddings(embeddings: Dict[str, np.ndarray], output_path: str, model_name: str = "unknown", embed_dim: int = 0, include_metadata: bool = True):
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    save_dict = {}
    for label, emb in embeddings.items():
        save_dict[f"emb_{label}"] = emb
    if include_metadata:
        metadata = {
            "model": model_name,
            "embedding_dim": embed_dim if embed_dim > 0 else list(embeddings.values())[0].shape[0],
            "num_prototypes": len(embeddings),
            "pooling_strategy": "last",
            "language": "en",
        }
        save_dict["metadata"] = metadata
    np.savez(output_path, **save_dict)


def save_embeddings_comprehensive(
    composite_embeddings: Dict[str, np.ndarray],
    tier_embeddings: Dict[str, Dict[str, np.ndarray]],
    use_detailed: bool,
    output_dir: str,
    model_name: str = "unknown",
    embed_dim: int = 0,
):
    os.makedirs(output_dir, exist_ok=True)
    if use_detailed:
        composite_output_path = os.path.join(output_dir, "composite_prototype_embeddings_detailed.npz")
    else:
        composite_output_path = os.path.join(output_dir, "composite_prototype_embeddings.npz")
    save_embeddings(composite_embeddings, composite_output_path, model_name=model_name, embed_dim=embed_dim)

    tier_output_path = os.path.join(output_dir, "tier_embeddings.npz")
    tier_save_dict = {}
    for tier_name, tier_embs in tier_embeddings.items():
        for name, emb in tier_embs.items():
            tier_save_dict[f"{tier_name}_{name}"] = emb
    np.savez(tier_output_path, **tier_save_dict)

    actual_dim = embed_dim if embed_dim > 0 else list(composite_embeddings.values())[0].shape[0]
    metadata = {
        "model": model_name,
        "embedding_dim": actual_dim,
        "num_composite": len(composite_embeddings),
        "trend_tier_count": len(tier_embeddings["trend"]),
        "rate_tier_count": len(tier_embeddings["rate"]),
        "intensity_tier_count": len(tier_embeddings["intensity"]),
    }
    metadata_path = os.path.join(output_dir, "embedding_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    index_path = os.path.join(output_dir, "prototype_index.txt")
    with open(index_path, "w") as f:
        f.write("# Composite Prototype Index\n")
        f.write("# Format: index -> prototype_label\n")
        for i, label in enumerate(sorted(composite_embeddings.keys())):
            f.write(f"{i}: {label}\n")


def load_embeddings(filepath: str) -> tuple:
    data = np.load(filepath, allow_pickle=True)
    embeddings = {}
    metadata = None
    for key in data.files:
        if key == "metadata":
            metadata = data[key].item()
        elif key.startswith("emb_"):
            label = key[4:]
            embeddings[label] = data[key]
    return embeddings, metadata


def compute_similarity_matrix(embeddings: Dict[str, np.ndarray]) -> tuple:
    labels = sorted(embeddings.keys())
    n = len(labels)
    similarity = np.zeros((n, n))
    for i, label1 in enumerate(labels):
        for j, label2 in enumerate(labels):
            emb1 = embeddings[label1]
            emb2 = embeddings[label2]
            sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
            similarity[i, j] = sim
    return similarity, labels


def generate_semantic_matrix(llm_type: str = 'gpt2', llm_path: str = None, use_detailed: bool = False) -> np.ndarray:
    tokenizer, model, _ = load_model(llm_type, model_path=llm_path)
    prototypes = get_valid_prototypes()
    embeddings = generate_prototype_embeddings(tokenizer, model, prototypes, use_detailed=use_detailed)
    labels = sorted(embeddings.keys())
    S = np.stack([embeddings[label] for label in labels], axis=0)
    return S
