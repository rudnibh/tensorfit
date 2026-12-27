"""Built-in PyTorch neural network catalog for analysis, profiling, and optimization."""

from tensorfit.models.catalog import (
    MODEL_CATALOG,
    ConfigurableAttentionNet,
    ConfigurableCNN,
    ConfigurableMLP,
    ConfigurableTransformerEncoder,
    build_builtin_model,
    list_builtin_models,
)

__all__ = [
    "MODEL_CATALOG",
    "ConfigurableAttentionNet",
    "ConfigurableCNN",
    "ConfigurableMLP",
    "ConfigurableTransformerEncoder",
    "build_builtin_model",
    "list_builtin_models",
]
