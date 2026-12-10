"""Local and Hugging Face Hub weight loading utilities for DiffDock-MLX.

MLX runtime module: never imports PyTorch.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import mlx.core as mx

from diffdock_mlx.config import ModelConfig, load_model_config

DEFAULT_HF_REPO_ID = "Tlint101/DiffDock-MLX"
DEFAULT_HF_REVISION = "main"

HF_REPO_ENV_VAR = "DIFFDOCK_MLX_HF_REPO"
HF_REVISION_ENV_VAR = "DIFFDOCK_MLX_HF_REVISION"
DOWNLOAD_DIR_ENV_VAR = "DIFFDOCK_MLX_DOWNLOAD_DIR"
DEFAULT_DOWNLOAD_DIR = Path("models")

_HF_ALLOW_PATTERNS = ["*.safetensors", "*.yml", "*.yaml", "*.json"]

_UPSTREAM_LEGACY_SCORE_DIRS = frozenset(
    {"./workdir/v1.1/score_model", "workdir/v1.1/score_model"}
)
_UPSTREAM_LEGACY_CONF_DIRS = frozenset(
    {"./workdir/v1.1/confidence_model", "workdir/v1.1/confidence_model"}
)


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, Mapping):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _is_offline_mode() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes"}


def _is_model_leaf_dir(path: Path) -> bool:
    return (path / "model.safetensors").is_file() and (path / "model_parameters.yml").is_file()


def _is_esm2_model_dir(path: Path) -> bool:
    return (
        (path / "config.json").is_file()
        and (path / "vocab.txt").is_file()
        and (path / "model.safetensors").is_file()
    )


def _explicit_download_dir(cfg: Any = None) -> Path | None:
    cfg_dl = _normalize_optional_path(_cfg_get(cfg, "download_dir"), frozenset())
    if cfg_dl is not None:
        return cfg_dl
    return _normalize_optional_path(os.environ.get(DOWNLOAD_DIR_ENV_VAR), frozenset())


def resolve_download_dir(cfg: Any = None) -> Path:
    """
    Return explicit ``download_dir`` / ``DIFFDOCK_MLX_DOWNLOAD_DIR`` or default ``./models``.

    :param cfg: Optional ``InferenceConfig`` or mapping providing ``download_dir``.
    :return: Resolved download root ``Path``.
    """
    explicit = _explicit_download_dir(cfg)
    return explicit if explicit is not None else DEFAULT_DOWNLOAD_DIR


def resolve_esm2_model_dir(cfg: Any = None) -> Path:
    """
    Resolve the local directory for ESM-2 650M model weights.

    Priority:
      1. Explicit ``cfg.download_dir`` or ``DIFFDOCK_MLX_DOWNLOAD_DIR`` -> ``<download_dir>/esm2``.
      2. Explicit non-legacy ``cfg.model_dir`` when ``<model_dir>/esm2`` already contains
         ``config.json``, ``vocab.txt``, and ``model.safetensors``.
      3. Default ``./models/esm2``.

    :param cfg: Optional ``InferenceConfig`` or mapping providing ``download_dir`` / ``model_dir``.
    :return: Local ``Path`` where ESM-2 weights are read from or downloaded to.
    """
    explicit_dl = _explicit_download_dir(cfg)
    if explicit_dl is not None:
        return explicit_dl / "esm2"
    bundle_dir = _normalize_optional_path(
        _cfg_get(cfg, "model_dir"), _UPSTREAM_LEGACY_SCORE_DIRS
    )
    if bundle_dir is not None and _is_esm2_model_dir(bundle_dir / "esm2"):
        return bundle_dir / "esm2"
    return DEFAULT_DOWNLOAD_DIR / "esm2"


def _validate_model_dir(path: Path, role: str) -> Path:
    resolved = path.expanduser()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Resolved {role} directory does not exist: {resolved}")
    st_path = resolved / "model.safetensors"
    yml_path = resolved / "model_parameters.yml"
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing {role} weights file: {st_path}")
    if not yml_path.is_file():
        raise FileNotFoundError(f"Missing {role} config file: {yml_path}")
    return resolved


def _normalize_optional_path(raw: Any, legacy_defaults: frozenset[str]) -> Path | None:
    if raw is None:
        return None
    raw_str = str(raw).strip()
    if not raw_str:
        return None
    p = Path(raw_str).expanduser()
    if raw_str in legacy_defaults and not _is_model_leaf_dir(p):
        return None
    return p


def _download_hf_snapshot(
    repo_id: str, revision: str, *, local_dir: Path | None = None
) -> Path:
    if not repo_id.strip():
        raise ValueError(
            "Hugging Face repo ID must be a non-empty string. "
            f"Pass --hf_repo_id or set {HF_REPO_ENV_VAR}."
        )

    from huggingface_hub import snapshot_download

    target_dir = local_dir if local_dir is not None else DEFAULT_DOWNLOAD_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        allow_patterns=_HF_ALLOW_PATTERNS,
        local_dir=str(target_dir),
        local_files_only=_is_offline_mode(),
    )
    return Path(snapshot_path)


def resolve_model_dirs(
    cfg: Any = None, *, require_confidence: bool = True
) -> tuple[Path, Path | None]:
    """
    Resolve ``(score_model_dir, confidence_model_dir)`` from local paths or HF Hub.

    Resolution priority:
      1. Explicit ``score_model_dir`` / ``confidence_model_dir`` on ``cfg``.
      2. Explicit ``model_dir`` bundle directory (containing ``score_model/`` and
         ``confidence_model/`` subdirectories, or a direct score leaf directory).
      3. ``download_dir`` (``cfg.download_dir`` / ``DIFFDOCK_MLX_DOWNLOAD_DIR``, defaulting to
         ``./models``): reuses already-populated ``score_model/`` / ``confidence_model/``
         leaves with zero network calls, otherwise downloads from HF Hub directly into
         ``local_dir=download_dir`` using ``cfg.hf_repo_id`` / ``DIFFDOCK_MLX_HF_REPO`` and
         ``cfg.hf_revision`` / ``DIFFDOCK_MLX_HF_REVISION`` (honoring ``HF_HUB_OFFLINE=1``
         and never writing to ``~/.cache/huggingface/hub/``).

    :param cfg: Optional ``InferenceConfig`` or mapping containing model path/HF overrides.
    :param require_confidence: When ``False``, skip confidence directory lookup and validation
        and return ``(score_dir, None)``.
    :return: Validated ``(score_model_dir, confidence_model_dir)`` tuple.
    :raises FileNotFoundError: If a resolved directory or required weight/config file is missing.
    :raises ValueError: If the resolved Hugging Face repo ID is empty.
    """
    score_dir = _normalize_optional_path(
        _cfg_get(cfg, "score_model_dir"), _UPSTREAM_LEGACY_SCORE_DIRS
    )
    conf_dir = (
        _normalize_optional_path(
            _cfg_get(cfg, "confidence_model_dir"), _UPSTREAM_LEGACY_CONF_DIRS
        )
        if require_confidence
        else None
    )
    bundle_dir = _normalize_optional_path(
        _cfg_get(cfg, "model_dir"), _UPSTREAM_LEGACY_SCORE_DIRS
    )
    target_download_dir = resolve_download_dir(cfg)

    if bundle_dir is not None:
        if not bundle_dir.exists():
            raise FileNotFoundError(
                f"Specified --model_dir does not exist: {bundle_dir}. "
                "Convert checkpoints first via `diffdock-mlx-convert` or omit --model_dir to "
                "use Hugging Face Hub."
            )
        if score_dir is None:
            candidate_score = bundle_dir / "score_model"
            if candidate_score.is_dir():
                score_dir = candidate_score
            elif _is_model_leaf_dir(bundle_dir):
                score_dir = bundle_dir
            else:
                score_dir = candidate_score
        if require_confidence and conf_dir is None:
            candidate_conf = bundle_dir / "confidence_model"
            if candidate_conf.is_dir() or not _is_model_leaf_dir(bundle_dir):
                conf_dir = candidate_conf

    if score_dir is None and _is_model_leaf_dir(target_download_dir / "score_model"):
        score_dir = target_download_dir / "score_model"
    if (
        require_confidence
        and conf_dir is None
        and _is_model_leaf_dir(target_download_dir / "confidence_model")
    ):
        conf_dir = target_download_dir / "confidence_model"

    if score_dir is None or (require_confidence and conf_dir is None):
        repo_id = (
            _cfg_get(cfg, "hf_repo_id")
            or os.environ.get(HF_REPO_ENV_VAR)
            or DEFAULT_HF_REPO_ID
        )
        revision = (
            _cfg_get(cfg, "hf_revision")
            or os.environ.get(HF_REVISION_ENV_VAR)
            or DEFAULT_HF_REVISION
        )
        snap_root = _download_hf_snapshot(
            str(repo_id), str(revision), local_dir=target_download_dir
        )
        if score_dir is None:
            score_dir = snap_root / "score_model"
        if require_confidence and conf_dir is None:
            conf_dir = snap_root / "confidence_model"

    validated_score = _validate_model_dir(score_dir, "score_model")
    validated_conf = (
        _validate_model_dir(conf_dir, "confidence_model")
        if require_confidence and conf_dir is not None
        else None
    )
    return validated_score, validated_conf


def load_model_parameters(model_dir: str | Path) -> ModelConfig:
    """
    Read ``model_parameters.yml`` from ``model_dir`` via safe YAML loading.

    :param model_dir: Directory containing ``model_parameters.yml``.
    :return: Parsed ``ModelConfig`` instance.
    """
    return load_model_config(
        Path(model_dir).expanduser() / "model_parameters.yml",
        allow_unsafe_yaml=False,
    )


def load_single_model(
    model_dir: str | Path,
    model_cls: type[Any],
    *,
    strict: bool = True,
    weights_filename: str = "model.safetensors",
) -> tuple[Any, ModelConfig]:
    """
    Instantiate ``model_cls`` from ``model_parameters.yml``, load safetensors, and set ``eval()``.

    :param model_dir: Directory containing ``model_parameters.yml`` and weights file.
    :param model_cls: Model class exposing ``from_config(params)`` (or accepting ``params``).
    :param strict: Whether to enforce exact weight-key matching in ``load_weights``.
    :param weights_filename: Safetensors filename inside ``model_dir``.
    :return: Tuple ``(model, model_config)`` with ``model`` in ``eval()`` mode.
    :raises FileNotFoundError: If ``weights_filename`` does not exist in ``model_dir``.
    :raises TypeError: If loaded weights are not a tensor dictionary.
    """
    resolved_dir = Path(model_dir).expanduser()
    params = load_model_parameters(resolved_dir)
    st_path = resolved_dir / weights_filename
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing safetensors weights file: {st_path}")

    if hasattr(model_cls, "from_config"):
        model = model_cls.from_config(params)
    else:
        model = model_cls(params)

    loaded = mx.load(str(st_path))
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected tensor dictionary in {st_path}, got {type(loaded).__name__}")
    model.load_weights(list(loaded.items()), strict=strict)
    model.eval()
    return model, params


def load_score_and_confidence_models(
    score_dir: str | Path,
    conf_dir: str | Path | None = None,
    *,
    strict: bool = True,
) -> tuple[Any, ModelConfig, Any | None, ModelConfig | None]:
    """
    Load DiffDock-MLX score and confidence models in ``eval()`` mode.

    :param score_dir: Directory containing score model config and safetensors weights.
    :param conf_dir: Optional directory containing confidence model config and weights.
    :param strict: Whether to enforce exact weight-key matching in ``load_weights``.
    :return: Tuple ``(score_model, score_cfg, conf_model, conf_cfg)`` where confidence
        entries are ``None`` when ``conf_dir`` is ``None``.
    """
    from diffdock_mlx.nn.score_model import DiffDockScoreModel

    score_model, score_params = load_single_model(score_dir, DiffDockScoreModel, strict=strict)
    if conf_dir is None:
        return score_model, score_params, None, None

    from diffdock_mlx.nn.confidence_model import DiffDockConfidenceModel

    conf_model, conf_params = load_single_model(conf_dir, DiffDockConfidenceModel, strict=strict)
    return score_model, score_params, conf_model, conf_params
