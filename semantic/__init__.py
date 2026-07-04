from .semantic_prototypes import (
    TrendDescriptor, RateDescriptor, IntensityDescriptor, CompositePrototype,
    TREND_TIER, RATE_TIER, INTENSITY_TIER,
    generate_composite_prototypes, get_valid_prototypes, get_all_prototypes,
    is_physically_valid, prototype_to_text, prototype_to_detailed_text,
    get_prototype_count,
)
from .generate_embeddings import (
    MODEL_CONFIGS, load_model, generate_embedding,
    generate_prototype_embeddings, generate_tier_embeddings,
    save_embeddings, save_embeddings_comprehensive, load_embeddings,
    compute_similarity_matrix, generate_semantic_matrix,
)
