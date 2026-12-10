"""Configuration dataclasses and 3-tier YAML/CLI loader for DiffDock-MLX.

Implements:
- ``InferenceConfig`` backed by bundled ``diffdock_mlx/default_inference_args.yaml``
  (all 30 verified upstream ``v1.1.3`` keys plus runtime/CLI fields).
- ``load_inference_config(config_path=None, cli_overrides=None)`` with strict 3-tier
  precedence: bundled defaults < ``--config`` YAML < explicit non-None CLI flags.
- ``ModelConfig`` & ``load_model_config(path)`` for upstream/custom ``model_parameters.yml``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

# Supported vina-metal>=0.2.0 scoring function presets (canonical + SMINA alias)
VALID_VINA_SCORING_FUNCTIONS: tuple[str, ...] = (
    "vina",
    "default",
    "vinardo",
    "ad4_scoring",
    "dkoes_scoring",
    "dkoes_fast",
)

# Supported PoseBusters validation modes and filtering policies
VALID_PB_MODES: tuple[str, ...] = ("dock", "dock_fast", "redock", "redock_fast")
VALID_PB_FILTERS: tuple[str, ...] = ("none", "rank", "drop")

# Fallback copy of the bundled default_inference_args.yaml keys
# used only if package resource reading is unavailable.
_FALLBACK_DEFAULT_INFERENCE_ARGS: dict[str, Any] = {
    "actual_steps": 19,
    "ckpt": "best_ema_inference_epoch_model.pt",
    "confidence_ckpt": "best_model_epoch75.pt",
    "confidence_model_dir": "./workdir/v1.1/confidence_model",
    "different_schedules": False,
    "inf_sched_alpha": 1.0,
    "inf_sched_beta": 1.0,
    "inference_steps": 20,
    "initial_noise_std_proportion": 1.4601642460337794,
    "limit_failures": 5,
    "model_dir": "./workdir/v1.1/score_model",
    "no_final_step_noise": True,
    "no_model": False,
    "no_random": False,
    "no_random_pocket": False,
    "ode": False,
    "old_filtering_model": True,
    "old_score_model": False,
    "pb_filter": "rank",
    "pb_mode": "dock",
    "posebusters": True,
    "poses": 10,
    "resample_rdkit": False,
    "sigma_schedule": "expbeta",
    "temp_psi_rot": 0.9022615585677628,
    "temp_psi_tor": 0.5946212391366862,
    "temp_psi_tr": 0.727287304570729,
    "temp_sampling_rot": 2.06391612594481,
    "temp_sampling_tor": 7.044261621607846,
    "temp_sampling_tr": 1.170050527854316,
    "temp_sigma_data_rot": 0.7464326999906034,
    "temp_sigma_data_tor": 0.6943254174849822,
    "temp_sigma_data_tr": 0.9299802531572672,
}


def load_bundled_default_inference_args() -> dict[str, Any]:
    """Load the 30 bundled upstream ``default_inference_args.yaml`` defaults."""
    try:
        yaml_res = resources.files("diffdock_mlx").joinpath("default_inference_args.yaml")
        text = yaml_res.read_text(encoding="utf-8")
        loaded = yaml.safe_load(text)
        if isinstance(loaded, dict):
            merged = dict(_FALLBACK_DEFAULT_INFERENCE_ARGS)
            merged.update(loaded)
            return merged
    except (FileNotFoundError, ModuleNotFoundError, OSError):
        pass
    return dict(_FALLBACK_DEFAULT_INFERENCE_ARGS)


@dataclass
class InferenceConfig:
    """Complete DiffDock-MLX inference configuration (30 upstream defaults + runtime args)."""

    # --- 30 upstream v1.1.3 default_inference_args.yaml keys ---
    actual_steps: int | None = 19
    ckpt: str = "best_ema_inference_epoch_model.pt"
    confidence_ckpt: str = "best_model_epoch75.pt"
    confidence_model_dir: str | None = "./workdir/v1.1/confidence_model"
    different_schedules: bool = False
    inf_sched_alpha: float = 1.0
    inf_sched_beta: float = 1.0
    inference_steps: int = 20
    initial_noise_std_proportion: float = 1.4601642460337794
    limit_failures: int = 5
    model_dir: str | None = "./workdir/v1.1/score_model"
    no_final_step_noise: bool = True
    no_model: bool = False
    no_random: bool = False
    no_random_pocket: bool = False
    ode: bool = False
    old_filtering_model: bool = True
    old_score_model: bool = False
    poses: int = 10
    resample_rdkit: bool = False
    sigma_schedule: str = "expbeta"
    temp_psi_rot: float = 0.9022615585677628
    temp_psi_tor: float = 0.5946212391366862
    temp_psi_tr: float = 0.727287304570729
    temp_sampling_rot: float = 2.06391612594481
    temp_sampling_tor: float = 7.044261621607846
    temp_sampling_tr: float = 1.170050527854316
    temp_sigma_data_rot: float = 0.7464326999906034
    temp_sigma_data_tor: float = 0.6943254174849822
    temp_sigma_data_tr: float = 0.9299802531572672

    # --- Runtime / CLI / I/O arguments ---
    complex_name: str | None = None
    protein_path: str | None = None
    protein_sequence: str | None = None
    ligand: str | None = None
    ligand_csv: str | None = None
    out_dir: str = "results/user_inference"
    sdf_mode: str = "single"
    out_csv: str | None = None
    batch_size: int = 10
    score_model_dir: str | None = None
    hf_repo_id: str | None = None
    hf_revision: str | None = None
    download_dir: str | None = None
    esm2_cache_dir: str | None = None
    seed: int | None = None
    choose_residue: bool = False
    vina_score: bool = True
    vina_sf: str = "vina"
    rank_by: str = "confidence"
    posebusters: bool = True
    pb_mode: str = "dock"
    pb_filter: str = "rank"
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.vina_sf = str(self.vina_sf).strip().lower()
        self.rank_by = str(self.rank_by).strip().lower()
        self.sdf_mode = str(self.sdf_mode).strip().lower()
        self.pb_mode = str(self.pb_mode).strip().lower()
        self.pb_filter = str(self.pb_filter).strip().lower()
        if self.poses <= 0:
            raise ValueError(f"poses must be positive, got {self.poses}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.sdf_mode not in ("single", "multiple"):
            raise ValueError(
                f"Unsupported sdf_mode {self.sdf_mode!r}; expected 'single' or 'multiple'."
            )
        if self.vina_sf not in VALID_VINA_SCORING_FUNCTIONS:
            raise ValueError(
                f"Unsupported vina_sf {self.vina_sf!r}; expected one of "
                f"{VALID_VINA_SCORING_FUNCTIONS}."
            )
        if self.rank_by not in ("confidence", "vina"):
            raise ValueError(
                f"Unsupported rank_by {self.rank_by!r}; expected 'confidence' or 'vina'."
            )
        if self.rank_by == "vina" and not self.vina_score:
            raise ValueError(
                "rank_by='vina' requires vina_score=True "
                "(cannot combine with --vina_score false / vina_score=False)."
            )
        if self.pb_mode not in VALID_PB_MODES:
            raise ValueError(
                f"Unsupported pb_mode {self.pb_mode!r}; expected one of {VALID_PB_MODES}."
            )
        if self.pb_filter not in VALID_PB_FILTERS:
            raise ValueError(
                f"Unsupported pb_filter {self.pb_filter!r}; expected one of {VALID_PB_FILTERS}."
            )

    @property
    def effective_steps(self) -> int:
        """Number of reverse diffusion steps actually executed."""
        return int(self.actual_steps if self.actual_steps is not None else self.inference_steps)

    @property
    def old_confidence_model(self) -> bool:
        """Upstream ``inference.py`` alias for ``old_filtering_model``."""
        return self.old_filtering_model

    @property
    def temp_sampling(self) -> tuple[float, float, float]:
        return (
            float(self.temp_sampling_tr),
            float(self.temp_sampling_rot),
            float(self.temp_sampling_tor),
        )

    @property
    def temp_psi(self) -> tuple[float, float, float]:
        return (
            float(self.temp_psi_tr),
            float(self.temp_psi_rot),
            float(self.temp_psi_tor),
        )

    @property
    def temp_sigma_data(self) -> tuple[float, float, float]:
        return (
            float(self.temp_sigma_data_tr),
            float(self.temp_sigma_data_rot),
            float(self.temp_sigma_data_tor),
        )


_INFERENCE_FIELD_NAMES: frozenset[str] = frozenset(
    f.name for f in fields(InferenceConfig) if f.name != "extra"
)

_FLOAT_INFERENCE_FIELDS: frozenset[str] = frozenset(
    {
        "inf_sched_alpha",
        "inf_sched_beta",
        "initial_noise_std_proportion",
        "temp_psi_rot",
        "temp_psi_tor",
        "temp_psi_tr",
        "temp_sampling_rot",
        "temp_sampling_tor",
        "temp_sampling_tr",
        "temp_sigma_data_rot",
        "temp_sigma_data_tor",
        "temp_sigma_data_tr",
    }
)

_INT_INFERENCE_FIELDS: frozenset[str] = frozenset(
    {
        "actual_steps",
        "batch_size",
        "inference_steps",
        "limit_failures",
        "poses",
        "seed",
    }
)

_BOOL_INFERENCE_FIELDS: frozenset[str] = frozenset(
    {
        "different_schedules",
        "no_final_step_noise",
        "no_model",
        "no_random",
        "no_random_pocket",
        "ode",
        "old_filtering_model",
        "old_score_model",
        "resample_rdkit",
        "choose_residue",
        "posebusters",
        "vina_score",
    }
)


def _normalize_tier_mapping(raw: Mapping[str, Any], *, drop_none: bool) -> dict[str, Any]:
    """Normalize config keys within one config tier."""
    items = {k: v for k, v in raw.items() if (not drop_none or v is not None)}
    out: dict[str, Any] = {}
    for key, value in items.items():
        if key == "old_confidence_model":
            if "old_filtering_model" not in items:
                out["old_filtering_model"] = value
        else:
            out[key] = value
    return out


def _parse_bool(key: str, value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    elif isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    raise ValueError(f"Invalid boolean value for {key!r}: {value!r}")


def _coerce_inference_value(key: str, value: Any) -> Any:
    if value is None:
        return None
    if key in _FLOAT_INFERENCE_FIELDS:
        return float(value)
    if key in _INT_INFERENCE_FIELDS:
        return int(value)
    if key in _BOOL_INFERENCE_FIELDS:
        return _parse_bool(key, value)
    if isinstance(value, Path):
        return str(value)
    return value


def load_inference_config(
    config_path: Path | str | None = None,
    cli_overrides: Mapping[str, Any] | None = None,
) -> InferenceConfig:
    """
    Load an ``InferenceConfig`` with strict 3-tier precedence.

    Precedence (lowest to highest):
    1. Bundled ``diffdock_mlx/default_inference_args.yaml`` defaults.
    2. User ``--config`` YAML file (if provided).
    3. Explicit non-``None`` CLI overrides (omitted CLI flags must be ``None`` so
       they never clobber YAML values).

    :param config_path: Optional path to a user YAML inference config file.
    :param cli_overrides: Optional mapping of explicit CLI or API overrides (``None`` values ignored).
    :return: Validated :class:`InferenceConfig` instance.
    :raises FileNotFoundError: If ``config_path`` is provided but does not exist.
    :raises TypeError: If the YAML root in ``config_path`` is not a mapping.
    :raises ValueError: If step counts, ``poses``, ``batch_size``, ``sdf_mode``, ``vina_sf``,
        or ``rank_by`` are invalid.
    """
    merged: dict[str, Any] = _normalize_tier_mapping(
        load_bundled_default_inference_args(), drop_none=False
    )

    if config_path is not None:
        cfg_file = Path(config_path)
        if not cfg_file.is_file():
            raise FileNotFoundError(f"Inference config YAML not found: {cfg_file}")
        user_raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
        if user_raw is None:
            user_raw = {}
        if not isinstance(user_raw, Mapping):
            raise TypeError(
                f"Expected YAML mapping in {cfg_file}, got {type(user_raw).__name__}"
            )
        merged.update(_normalize_tier_mapping(user_raw, drop_none=False))

    if cli_overrides is not None:
        norm_cli = _normalize_tier_mapping(cli_overrides, drop_none=True)
        merged.update(norm_cli)
        # Explicit CLI --rank_by vina overrides a YAML vina_score: false unless CLI also disabled it
        if (
            str(norm_cli.get("rank_by", "")).strip().lower() == "vina"
            and "vina_score" not in norm_cli
        ):
            merged["vina_score"] = True

    kwargs: dict[str, Any] = {}
    extra: dict[str, Any] = {}
    for key, value in merged.items():
        if key in _INFERENCE_FIELD_NAMES:
            kwargs[key] = _coerce_inference_value(key, value)
        else:
            extra[key] = value
    if extra:
        kwargs["extra"] = extra

    cfg = InferenceConfig(**kwargs)
    if cfg.inference_steps <= 0:
        raise ValueError(f"inference_steps must be positive, got {cfg.inference_steps}")
    if cfg.effective_steps <= 0 or cfg.effective_steps > cfg.inference_steps:
        raise ValueError(
            f"actual_steps ({cfg.effective_steps}) must be in [1, inference_steps={cfg.inference_steps}]"
        )
    if cfg.poses <= 0:
        raise ValueError(f"poses must be positive, got {cfg.poses}")
    return cfg


@dataclass
class ModelConfig(Mapping[str, Any]):
    """Typed Mapping view of an upstream or custom DiffDock ``model_parameters.yml`` file."""

    # Architecture
    ns: int = 48
    nv: int = 10
    num_conv_layers: int = 11
    num_prot_emb_layers: int = 0
    sh_lmax: int = 2
    all_atoms: bool = False
    use_second_order_repr: bool = False
    no_batch_norm: bool = False
    dropout: float = 0.1
    confidence_no_batchnorm: bool = False
    confidence_dropout: float = 0.0
    rmsd_classification_cutoff: float | list[float] | None = None
    embed_also_ligand: bool = False
    reduce_pseudoscalars: bool = False
    no_differentiate_convolutions: bool = False
    tp_weights_layers: int = 2
    depthwise_convolution: bool = False
    embedding_type: str = "sinusoidal"
    embedding_scale: float = 10000.0
    sigma_embed_dim: int = 32
    distance_embed_dim: int = 32
    cross_distance_embed_dim: int = 32
    not_fixed_center_conv: bool = False
    scale_by_sigma: bool = True
    norm_by_sigma: bool = False
    smooth_edges: bool = False
    odd_parity: bool = False
    no_torsion: bool = False
    remove_hs: bool = True
    use_old_atom_encoder: bool | None = None
    use_original_model_cache: bool = False
    no_aminoacid_identities: bool = False
    include_miscellaneous_atoms: bool = False
    sidechain_loss_weight: float = 0.0
    backbone_loss_weight: float = 0.0
    affinity_prediction: bool = False
    parallel: int = 1

    # Graph / cutoff parameters
    max_radius: float = 5.0
    receptor_radius: float = 15.0
    c_alpha_max_neighbors: int = 24
    atom_radius: float = 5.0
    atom_max_neighbors: int = 8
    not_knn_only_graph: bool = False
    dynamic_max_cross: bool = True
    cross_max_distance: float = 80.0
    cross_cutoff_weight: float = 3.0
    cross_cutoff_bias: float = 20.0
    crop_beyond: float | None = None

    # Noise schedule bounds
    tr_sigma_min: float = 0.1
    tr_sigma_max: float = 19.0
    rot_sigma_min: float = 0.03
    rot_sigma_max: float = 1.55
    tor_sigma_min: float = 0.0314
    tor_sigma_max: float = 3.14
    sigma_schedule: str = "expbeta"
    separate_noise_schedule: bool = False

    # LM embeddings
    esm_embeddings_path: str | None = None
    esm_embeddings_model: str | None = None
    pdbbind_esm_embeddings_path: str | None = None
    moad_esm_embeddings_path: str | None = None
    pdbsidechain_esm_embeddings_path: str | None = None
    lm_embedding_type: str | None = None

    # Full verbatim YAML dict
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def batch_norm(self) -> bool:
        return not self.no_batch_norm

    @property
    def knn_only_graph(self) -> bool:
        return not self.not_knn_only_graph

    @property
    def fixed_center_conv(self) -> bool:
        return not self.not_fixed_center_conv

    @property
    def differentiate_convolutions(self) -> bool:
        return not self.no_differentiate_convolutions

    @property
    def num_confidence_outputs(self) -> int:
        if isinstance(self.rmsd_classification_cutoff, list):
            return len(self.rmsd_classification_cutoff) + 1
        return 1

    @property
    def has_lm_embeddings(self) -> bool:
        return any(
            v is not None
            for v in (
                self.lm_embedding_type,
                self.esm_embeddings_path,
                self.esm_embeddings_model,
                self.pdbbind_esm_embeddings_path,
                self.moad_esm_embeddings_path,
                self.pdbsidechain_esm_embeddings_path,
            )
        )

    def __iter__(self) -> Iterator[str]:
        return iter(self.raw)

    def __len__(self) -> int:
        return len(self.raw)

    def __getitem__(self, key: str) -> Any:
        if key in self.raw:
            return self.raw[key]
        if key in _MODEL_CONFIG_PUBLIC_KEYS:
            return getattr(self, key)
        raise KeyError(key)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelConfig:
        """Construct ``ModelConfig`` from a parsed ``model_parameters.yml`` mapping."""
        raw = dict(data)
        known = {f.name for f in fields(cls) if f.name != "raw"}
        kwargs: dict[str, Any] = {"raw": raw}
        for key in known:
            if key in raw:
                val = raw[key]
                if val is not None and key in {
                    "embedding_scale",
                    "dropout",
                    "confidence_dropout",
                    "sidechain_loss_weight",
                    "backbone_loss_weight",
                    "max_radius",
                    "receptor_radius",
                    "atom_radius",
                    "cross_max_distance",
                    "cross_cutoff_weight",
                    "cross_cutoff_bias",
                    "crop_beyond",
                    "tr_sigma_min",
                    "tr_sigma_max",
                    "rot_sigma_min",
                    "rot_sigma_max",
                    "tor_sigma_min",
                    "tor_sigma_max",
                }:
                    val = float(val)
                kwargs[key] = val

        # Resolve upstream lm_embedding_type convention if omitted in YAML
        if kwargs.get("lm_embedding_type") is None:
            if raw.get("esm_embeddings_model") is not None:
                kwargs["lm_embedding_type"] = raw["esm_embeddings_model"]
            elif any(
                raw.get(k) is not None
                for k in (
                    "pdbbind_esm_embeddings_path",
                    "moad_esm_embeddings_path",
                    "pdbsidechain_esm_embeddings_path",
                )
            ):
                kwargs["lm_embedding_type"] = "precomputed"
            elif raw.get("esm_embeddings_path") is not None:
                kwargs["lm_embedding_type"] = "esm"

        return cls(**kwargs)

    @classmethod
    def from_yaml(
        cls,
        path: Path | str,
        *,
        allow_unsafe_yaml: bool = False,
    ) -> ModelConfig:
        """
        Load a ``ModelConfig`` from a ``model_parameters.yml`` file.

        :param path: Path to the YAML parameter file.
        :param allow_unsafe_yaml: If ``True``, fall back to ``yaml.full_load`` when unsafe tags
            (e.g. ``!!python/tuple``) are present; defaults to ``False`` (strict ``yaml.safe_load``).
        :return: Parsed :class:`ModelConfig` instance.
        :raises FileNotFoundError: If ``path`` does not exist.
        :raises TypeError: If the YAML document is not a mapping.
        """
        yml_path = Path(path)
        if not yml_path.is_file():
            raise FileNotFoundError(f"Model parameters YAML not found: {yml_path}")
        text = yml_path.read_text(encoding="utf-8")
        try:
            loaded = yaml.safe_load(text)
        except yaml.YAMLError:
            if not allow_unsafe_yaml:
                raise
            loaded = yaml.full_load(text)
        if not isinstance(loaded, Mapping):
            raise TypeError(
                f"Expected YAML mapping in {yml_path}, got {type(loaded).__name__}"
            )
        return cls.from_dict(loaded)


_MODEL_CONFIG_PUBLIC_KEYS: frozenset[str] = frozenset(
    {f.name for f in fields(ModelConfig) if f.name != "raw"}
    | {
        "batch_norm",
        "knn_only_graph",
        "fixed_center_conv",
        "differentiate_convolutions",
        "num_confidence_outputs",
        "has_lm_embeddings",
    }
)


def load_model_config(
    path: Path | str,
    *,
    allow_unsafe_yaml: bool = False,
) -> ModelConfig:
    """
    Load a ``ModelConfig`` from a ``model_parameters.yml`` path or containing directory.

    :param path: Path to ``model_parameters.yml`` or a model directory containing it.
    :param allow_unsafe_yaml: If ``True``, allow non-safe YAML tags via ``yaml.full_load``.
    :return: Parsed :class:`ModelConfig` instance.
    :raises FileNotFoundError: If the YAML file cannot be found.
    """
    target = Path(path)
    if target.is_dir():
        target = target / "model_parameters.yml"
    return ModelConfig.from_yaml(target, allow_unsafe_yaml=allow_unsafe_yaml)


__all__ = [
    "VALID_PB_FILTERS",
    "VALID_PB_MODES",
    "VALID_VINA_SCORING_FUNCTIONS",
    "InferenceConfig",
    "ModelConfig",
    "load_bundled_default_inference_args",
    "load_inference_config",
    "load_model_config",
]
