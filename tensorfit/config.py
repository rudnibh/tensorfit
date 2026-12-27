"""Environment-based configuration and canonical research defaults for TensorFit."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_DIMENSIONS: tuple[int, ...] = (
    31, 32, 33,
    63, 64, 65,
    95, 96, 97,
    127, 128, 129,
    191, 192, 193,
    255, 256, 257,
    383, 384, 385,
    497, 511, 512, 513,
    767, 768, 769,
    1023, 1024, 1025,
)

ALIGNMENT_CLIFF_DIMENSIONS: tuple[int, ...] = (
    63, 64, 65,
    127, 128, 129,
    255, 256, 257,
    480, 496, 497, 504, 511, 512, 513, 520,
)

DEFAULT_BATCH_SIZES: tuple[int, ...] = (1, 8, 16, 32, 64, 128)

SUPPORTED_OPERATIONS: tuple[str, ...] = (
    "matmul",
    "bmm",
    "linear",
    "conv2d",
    "attention",
    "quantized_linear",
)

SUPPORTED_PRECISIONS: tuple[str, ...] = ("fp32", "fp16", "bf16", "int8")


def _default_project_root() -> Path:
    env_root = os.getenv("TENSORFIT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    project_root: Path = field(default_factory=_default_project_root)
    results_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("TENSORFIT_RESULTS_DIR", str(_default_project_root() / "results"))
        ).resolve()
    )
    database_url: str = field(
        default_factory=lambda: os.getenv(
            "TENSORFIT_DATABASE_URL",
            f"sqlite:///{(_default_project_root() / 'results' / 'tensorfit.db').resolve()}",
        )
    )
    max_upload_mb: int = field(
        default_factory=lambda: int(os.getenv("TENSORFIT_MAX_UPLOAD_MB", "50"))
    )
    default_seed: int = field(
        default_factory=lambda: int(os.getenv("TENSORFIT_SEED", "42"))
    )
    log_level: str = field(default_factory=lambda: os.getenv("TENSORFIT_LOG_LEVEL", "INFO"))

    @property
    def artifacts_dir(self) -> Path:
        return self.results_dir / "artifacts"

    @property
    def traces_dir(self) -> Path:
        return self.results_dir / "traces"

    @property
    def uploads_dir(self) -> Path:
        return self.results_dir / "uploads"

    @property
    def figures_dir(self) -> Path:
        return self.results_dir / "figures"

    def ensure_dirs(self) -> None:
        for path in (
            self.results_dir,
            self.artifacts_dir,
            self.traces_dir,
            self.uploads_dir,
            self.figures_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
