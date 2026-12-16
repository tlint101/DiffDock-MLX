"""Configuration dataclasses and 3-tier YAML/CLI loader for DiffDock-MLX.

Implements:
- ``InferenceConfig`` backed by bundled ``diffdock_mlx/default_inference_args.yaml``
  (all 30 verified upstream ``v1.1.3`` keys plus runtime/CLI fields).
- ``load_inference_config(config_path=None, cli_overrides=None)`` with strict 3-tier
  precedence: bundled defaults < ``--config`` YAML < explicit non-None CLI flags.
- ``ModelConfig`` & ``load_model_config(path)`` for upstream/custom ``model_parameters.yml``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields, replace
from importlib import resources
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# Supported docking workflows (blind DiffDock-L vs. rigid pocket-targeted DiffDock-Pocket/RLDiff)
VALID_DOCKING_TYPES: tuple[str, ...] = ("blind", "pocket")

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
REDOCK_PB_MODES: frozenset[str] = frozenset({"redock", "redock_fast"})
VALID_PB_FILTERS: tuple[str, ...] = ("none", "rank", "drop")

# Supported 3D ligand structure file suffixes (shared by CLI and ligand featurization)
SUPPORTED_LIGAND_SUFFIXES: tuple[str, ...] = (".mol2", ".sdf", ".pdbqt", ".pdb")

# Pocket-mode diffusion defaults applied in load_inference_config ONLY when type == "pocket"
# and not explicitly overridden by user YAML or CLI flags (RLDiff 20/20 steps, no temp scaling).
POCKET_DEFAULT_INFERENCE_ARGS: Mapping[str, Any] = MappingProxyType(
    {
        "inference_steps": 20,
        "actual_steps": 20,
        "temp_sampling_tr": 1.0,
        "temp_sampling_rot": 1.0,
        "temp_sampling_tor": 1.0,
        "temp_psi_tr": 0.0,
        "temp_psi_rot": 0.0,
        "temp_psi_tor": 0.0,
        "initial_noise_std_proportion": -1.0,
    }
)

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
    """
    Complete DiffDock-MLX inference configuration (30 upstream defaults + runtime args).

    Seven upstream ``v1.1.3`` keys (``ckpt``, ``confidence_ckpt``, ``different_schedules``,
    ``limit_failures``, ``old_filtering_model`` / ``old_confidence_model`` alias,
    ``old_score_model``, and ``resample_rdkit``) are preserved as typed no-op compatibility
    fields so upstream YAML configs load cleanly without landing in :attr:`extra`.
    Unrecognized keys are retained in :attr:`extra` with a logged warning.
    """

    # --- 30 upstream v1.1.3 default_inference_args.yaml keys ---
    actual_steps: int | None = 19
    ckpt: str = "best_ema_inference_epoch_model.pt"  # Upstream v1.1.3 no-op compat field
    confidence_ckpt: str = "best_model_epoch75.pt"  # Upstream v1.1.3 no-op compat field
    confidence_model_dir: str | None = "./workdir/v1.1/confidence_model"
    different_schedules: bool = False  # Upstream v1.1.3 no-op compat field
    inf_sched_alpha: float = 1.0
    inf_sched_beta: float = 1.0
    inference_steps: int = 20
    initial_noise_std_proportion: float = 1.4601642460337794
    limit_failures: int = 5  # Upstream v1.1.3 no-op compat field
    model_dir: str | None = "./workdir/v1.1/score_model"
    no_final_step_noise: bool = True
    no_model: bool = False
    no_random: bool = False
    no_random_pocket: bool = False
    ode: bool = False
    old_filtering_model: bool = True  # Upstream v1.1.3 no-op compat field
    old_score_model: bool = False  # Upstream v1.1.3 no-op compat field
    poses: int = 10
    resample_rdkit: bool = False  # Upstream v1.1.3 no-op compat field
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
    type: str = "blind"
    ref_ligand: str | None = None
    pocket_center: tuple[float, float, float] | None = None
    pocket_buffer: float = 10.0
    include_hetatm: bool = False
    skip_confidence: bool = False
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
        for str_field in ("type", "vina_sf", "rank_by", "sdf_mode", "pb_mode", "pb_filter"):
            setattr(self, str_field, str(getattr(self, str_field)).strip().lower())
        if self.ref_ligand is not None:
            self.ref_ligand = str(self.ref_ligand).strip() or None
        self.pocket_center = _parse_pocket_center(self.pocket_center)
        for float_field in sorted(_FLOAT_INFERENCE_FIELDS):
            setattr(self, float_field, _parse_float(float_field, getattr(self, float_field)))
        for bool_field in sorted(_BOOL_INFERENCE_FIELDS):
            setattr(self, bool_field, _parse_bool(bool_field, getattr(self, bool_field)))
        for int_field in sorted(_INT_INFERENCE_FIELDS):
            val = getattr(self, int_field)
            if val is not None or int_field not in ("actual_steps", "seed"):
                setattr(self, int_field, _parse_int(int_field, val))
        if self.type not in VALID_DOCKING_TYPES:
            raise ValueError(
                f"Unsupported type {self.type!r}; expected one of {VALID_DOCKING_TYPES}."
            )
        if self.pocket_buffer < 0.0:
            raise ValueError(
                f"pocket_buffer must be a finite non-negative number, got {self.pocket_buffer!r}."
            )
        if self.inference_steps <= 0:
            raise ValueError(f"inference_steps must be positive, got {self.inference_steps}")
        eff_steps = self.effective_steps
        if eff_steps <= 0 or eff_steps > self.inference_steps:
            raise ValueError(
                f"actual_steps ({eff_steps}) must be in [1, inference_steps={self.inference_steps}]"
            )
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
        """Upstream ``v1.1.3`` ``inference.py`` no-op compatibility alias for ``old_filtering_model``."""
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
        "pocket_buffer",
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
        "choose_residue",
        "different_schedules",
        "include_hetatm",
        "no_final_step_noise",
        "no_model",
        "no_random",
        "no_random_pocket",
        "ode",
        "old_filtering_model",
        "old_score_model",
        "posebusters",
        "resample_rdkit",
        "skip_confidence",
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


def _parse_int(key: str, value: Any) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{key} must be an integer, got bool {value!r}")
    return int(value)


def _parse_float(key: str, value: Any) -> float:
    """
    Coerce and validate a finite floating-point inference parameter.

    :param key: Configuration field name used in error messages.
    :param value: Candidate numeric value or numeric string (``bool`` rejected).
    :return: Validated finite ``float``.
    :raises TypeError: If ``value`` is a ``bool`` or non-convertible type.
    :raises ValueError: If ``value`` is non-numeric or non-finite (``NaN`` / ``±Inf``).
    """
    if isinstance(value, bool):
        raise TypeError(f"{key} must be a finite float, got bool {value!r}")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{key} must be a finite number, got {value!r}")
    return parsed


def _parse_pocket_center(value: Any) -> tuple[float, float, float] | None:
    """
    Parse and validate an optional 3D pocket center coordinate triple.

    Accepts ``None``, a 3-element numeric sequence ``(x, y, z)`` / ``[x, y, z]``,
    or a comma-separated string ``"X,Y,Z"``.

    :param value: Raw pocket center specification.
    :return: Validated ``(x, y, z)`` float tuple, or ``None``.
    :raises ValueError: If the value does not contain 3 finite numbers.
    """
    if value is None:
        return None
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) != 3:
            raise ValueError(
                f"Invalid pocket_center {value!r}; expected 3 comma-separated floats 'X,Y,Z'."
            )
        try:
            coords = (float(parts[0]), float(parts[1]), float(parts[2]))
        except ValueError as exc:
            raise ValueError(
                f"Invalid pocket_center {value!r}; expected 3 comma-separated floats 'X,Y,Z'."
            ) from exc
    elif isinstance(value, (tuple, list)) or (
        hasattr(value, "__len__")
        and hasattr(value, "__iter__")
        and not isinstance(value, (bytes, bytearray, Mapping))
    ):
        seq = list(value)
        if len(seq) != 3:
            raise ValueError(
                f"Invalid pocket_center {value!r}; expected exactly 3 coordinates (x, y, z)."
            )
        try:
            coords = (float(seq[0]), float(seq[1]), float(seq[2]))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid pocket_center {value!r}; expected 3 finite numeric coordinates."
            ) from exc
    else:
        raise ValueError(
            f"Invalid pocket_center {value!r}; expected a 3-tuple of finite floats or 'X,Y,Z' string."
        )
    if not all(math.isfinite(c) for c in coords):
        raise ValueError(f"pocket_center coordinates must be finite numbers, got {coords!r}.")
    return coords


def _coerce_inference_value(key: str, value: Any) -> Any:
    if value is None:
        return None
    if key == "pocket_center":
        return _parse_pocket_center(value)
    if key in _FLOAT_INFERENCE_FIELDS:
        return _parse_float(key, value)
    if key in _INT_INFERENCE_FIELDS:
        return _parse_int(key, value)
    if key in _BOOL_INFERENCE_FIELDS:
        return _parse_bool(key, value)
    if isinstance(value, Path):
        return str(value)
    return value


def _split_and_coerce_inference_fields(
    mapping: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split a normalized mapping into coerced :class:`InferenceConfig` fields and extra keys."""
    known: dict[str, Any] = {}
    extra: dict[str, Any] = {}
    for key, value in mapping.items():
        if key in _INFERENCE_FIELD_NAMES:
            known[key] = _coerce_inference_value(key, value)
        else:
            extra[key] = value
    if extra:
        logger.warning(
            "Unrecognized InferenceConfig key(s) stored in extra: %s",
            ", ".join(sorted(extra)),
        )
    return known, extra


def _apply_vina_and_pocket_override_rules(
    target: dict[str, Any],
    override_tier: Mapping[str, Any],
) -> None:
    """Apply ``rank_by='vina'`` auto-enable and ``ref_ligand``/``pocket_center`` mutual exclusion."""
    if (
        str(override_tier.get("rank_by") or "").strip().lower() == "vina"
        and "vina_score" not in override_tier
    ):
        target["vina_score"] = True

    ref_raw = override_tier.get("ref_ligand")
    has_ref = ref_raw is not None and bool(str(ref_raw).strip())
    center_raw = override_tier.get("pocket_center")
    has_center = center_raw is not None and (
        not isinstance(center_raw, str) or bool(center_raw.strip())
    )
    if has_ref and not has_center:
        target["pocket_center"] = None
    elif has_center and not has_ref:
        target["ref_ligand"] = None


def load_inference_config(
    config_path: Path | str | None = None,
    cli_overrides: Mapping[str, Any] | None = None,
) -> InferenceConfig:
    """
    Load an ``InferenceConfig`` with strict 3-tier precedence.

    Precedence (lowest to highest):
    1. Bundled ``diffdock_mlx/default_inference_args.yaml`` defaults (plus
       :data:`POCKET_DEFAULT_INFERENCE_ARGS` when the effective ``type`` is
       ``"pocket"``).
    2. User ``--config`` YAML file (if provided).
    3. Explicit non-``None`` CLI overrides (omitted CLI flags must be ``None`` so
       they never clobber YAML values).

    :param config_path: Optional path to a user YAML inference config file.
    :param cli_overrides: Optional mapping of explicit CLI or API overrides (``None`` values ignored).
    :return: Validated :class:`InferenceConfig` instance.
    :raises FileNotFoundError: If ``config_path`` is provided but does not exist.
    :raises TypeError: If the YAML root in ``config_path`` is not a mapping.
    :raises ValueError: If step counts, ``type``, ``pocket_center``, ``pocket_buffer``,
        ``poses``, ``batch_size``, ``sdf_mode``, ``vina_sf``, or ``rank_by`` are invalid.
    """
    bundled: dict[str, Any] = _normalize_tier_mapping(
        load_bundled_default_inference_args(), drop_none=False
    )

    norm_yaml: dict[str, Any] = {}
    if config_path is not None:
        cfg_file = Path(config_path).expanduser()
        if not cfg_file.is_file():
            raise FileNotFoundError(f"Inference config YAML not found: {cfg_file}")
        user_raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
        if user_raw is None:
            user_raw = {}
        if not isinstance(user_raw, Mapping):
            raise TypeError(
                f"Expected YAML mapping in {cfg_file}, got {user_raw.__class__.__name__}"
            )
        norm_yaml = _normalize_tier_mapping(user_raw, drop_none=False)

    norm_cli: dict[str, Any] = (
        _normalize_tier_mapping(cli_overrides, drop_none=True)
        if cli_overrides is not None
        else {}
    )

    raw_type: Any = bundled.get("type", "blind")
    if "type" in norm_yaml:
        raw_type = norm_yaml["type"]
    if "type" in norm_cli:
        raw_type = norm_cli["type"]
    effective_type = str(raw_type).strip().lower() if raw_type is not None else ""

    merged: dict[str, Any] = dict(bundled)
    if effective_type == "pocket":
        merged.update(POCKET_DEFAULT_INFERENCE_ARGS)
    merged.update(norm_yaml)
    merged.update(norm_cli)

    _apply_vina_and_pocket_override_rules(merged, norm_cli)
    if (
        str(merged.get("rank_by") or "").strip().lower() == "vina"
        and "rank_by" in norm_yaml
        and "vina_score" not in norm_yaml
        and "vina_score" not in norm_cli
    ):
        merged["vina_score"] = True

    # Resolve/clamp default actual_steps when inference_steps is overridden without actual_steps
    if "actual_steps" not in norm_cli and (
        "inference_steps" in norm_cli
        or ("inference_steps" in norm_yaml and "actual_steps" not in norm_yaml)
    ):
        eff_inf = _coerce_inference_value("inference_steps", merged.get("inference_steps"))
        if eff_inf is not None and eff_inf > 0:
            if effective_type == "pocket" and "actual_steps" not in norm_yaml:
                merged["actual_steps"] = eff_inf
            else:
                cur_act = _coerce_inference_value("actual_steps", merged.get("actual_steps"))
                if cur_act is not None and cur_act > eff_inf:
                    merged["actual_steps"] = eff_inf

    kwargs, extra = _split_and_coerce_inference_fields(merged)
    if extra:
        kwargs["extra"] = extra

    return InferenceConfig(**kwargs)


def merge_inference_config(
    base: InferenceConfig | None,
    overrides: Mapping[str, Any] | None = None,
) -> InferenceConfig:
    """
    Merge explicit overrides onto an optional base :class:`InferenceConfig`.

    Delegates to :func:`load_inference_config` when ``base`` is ``None``. Otherwise applies
    only keys present in ``overrides`` (preserving explicit ``None`` values), enforces
    ``rank_by="vina"`` and pocket-site rules, switches untouched defaults symmetrically across
    ``blind`` <-> ``pocket`` transitions, clamps omitted ``actual_steps``, and validates bounds.

    :param base: Optional base :class:`InferenceConfig` to patch, or ``None`` to load defaults.
    :param overrides: Optional mapping of explicit field overrides.
    :return: Validated :class:`InferenceConfig` instance.
    :raises ValueError: If any overridden field or step/pose bound is invalid.
    """
    if base is None:
        return load_inference_config(cli_overrides=overrides)

    norm = _normalize_tier_mapping(overrides, drop_none=False) if overrides is not None else {}
    patch, extra_updates = _split_and_coerce_inference_fields(norm)
    patch["extra"] = {**base.extra, **extra_updates} if extra_updates else dict(base.extra)

    _apply_vina_and_pocket_override_rules(patch, patch)

    raw_eff_type = patch.get("type", base.type)
    eff_type = str(raw_eff_type).strip().lower() if raw_eff_type is not None else ""
    switched_to_pocket = eff_type == "pocket" and base.type != "pocket"
    switched_to_blind = eff_type == "blind" and base.type != "blind"
    if switched_to_pocket or switched_to_blind:
        bundled_blind = _normalize_tier_mapping(
            load_bundled_default_inference_args(), drop_none=False
        )
        eff_inf = patch.get("inference_steps", base.inference_steps)
        for p_key, p_val in POCKET_DEFAULT_INFERENCE_ARGS.items():
            if p_key in patch:
                continue
            blind_val = _coerce_inference_value(p_key, bundled_blind.get(p_key))
            from_val, to_val = (blind_val, p_val) if switched_to_pocket else (p_val, blind_val)
            if getattr(base, p_key, None) == from_val:
                if switched_to_pocket and p_key == "actual_steps" and eff_inf and eff_inf > 0:
                    to_val = eff_inf
                patch[p_key] = to_val

    if "actual_steps" not in norm and (
        "inference_steps" in norm or switched_to_pocket or switched_to_blind
    ):
        eff_inf = patch.get("inference_steps", base.inference_steps)
        eff_act = patch.get("actual_steps", base.actual_steps)
        if eff_inf is not None and eff_inf > 0 and eff_act is not None and eff_act > eff_inf:
            patch["actual_steps"] = eff_inf

    return replace(base, **patch)


_LM_EMBEDDING_KEYS: tuple[str, ...] = (
    "esm_embeddings_path",
    "esm_embeddings_model",
    "pdbbind_esm_embeddings_path",
    "moad_esm_embeddings_path",
    "pdbsidechain_esm_embeddings_path",
)


def resolve_lm_config(params: Mapping[str, Any]) -> tuple[str | None, int]:
    """
    Resolve language-model embedding mode and width from ``model_parameters.yml``.

    Unifies LM-embedding resolution across :class:`ModelConfig`, ``DiffDockScoreModel``,
    ``DiffDockAllAtomScoreModel``, and ``DiffDockConfidenceModel``, handling
    ``no_aminoacid_identities``, explicit ``lm_embedding_type=False``, raw
    ``esm_embeddings_model`` passthrough from :meth:`ModelConfig.from_dict`, and
    explicit ``lm_embedding_dim`` overrides.

    :param params: Mapping or :class:`ModelConfig` loaded from ``model_parameters.yml``.
    :return: Pair ``(lm_embedding_type, lm_embedding_dim)``.
    """
    if bool(params.get("no_aminoacid_identities", False)):
        return None, 0

    explicit = params.get("lm_embedding_type")
    if explicit is False:
        return None, 0

    lm_type: str | None
    if explicit is not None:
        lm_type = str(explicit)
        if lm_type not in ("esm", "precomputed") and params.get("esm_embeddings_model") == lm_type:
            lm_type = "esm"
    else:
        lm_type = "esm" if any(params.get(k) is not None for k in _LM_EMBEDDING_KEYS) else None

    if params.get("lm_embedding_dim") is not None:
        explicit_dim = int(params["lm_embedding_dim"])
        lm_dim = explicit_dim if (lm_type is not None or explicit_dim > 0) else 0
    else:
        lm_dim = 1280 if lm_type is not None else 0

    return lm_type, lm_dim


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
    sc_rmsd_classification_cutoff: float | list[float] | None = None
    flexible_sidechains: bool = False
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

    # Graph / cutoff / pocket parameters
    max_radius: float = 5.0
    receptor_radius: float = 15.0
    rec_distance_expansion_max: float = 30.0
    c_alpha_max_neighbors: int = 24
    atom_radius: float = 5.0
    atom_max_neighbors: int = 8
    not_fixed_knn_radius_graph: bool = False
    not_knn_only_graph: bool = False
    dynamic_max_cross: bool = True
    cross_max_distance: float = 80.0
    cross_cutoff_weight: float = 3.0
    cross_cutoff_bias: float = 20.0
    crop_beyond: float | None = None
    pocket_reduction: bool = False
    pocket_buffer: float = 10.0
    pocket_cutoff: float = 5.0
    pocket_reduction_mode: str = "center-dist"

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
    lm_embedding_type: str | bool | None = None

    # Full verbatim YAML dict
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def all_atom(self) -> bool:
        """Alias for ``all_atoms`` matching legacy ``all_atom`` YAML keys."""
        return self.all_atoms

    @property
    def batch_norm(self) -> bool:
        return not self.no_batch_norm

    @property
    def fixed_knn_radius_graph(self) -> bool:
        return not self.not_fixed_knn_radius_graph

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
        """Whether this model expects language-model residue embeddings (``lm_embedding_dim > 0``)."""
        _, lm_dim = resolve_lm_config(self)
        return lm_dim > 0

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
        """
        Construct ``ModelConfig`` from a parsed ``model_parameters.yml`` mapping.

        Resolves legacy aliases (``all_atom`` -> ``all_atoms``, ``rec_max_radius`` ->
        ``rec_distance_expansion_max`` defaulting to ``30.0`` per upstream ``get_model()``)
        and upstream ``lm_embedding_type`` conventions.

        :param data: Parsed YAML mapping from ``model_parameters.yml``.
        :return: Populated :class:`ModelConfig` instance.
        """
        raw = dict(data)
        known = {f.name for f in fields(cls) if f.name != "raw"}
        kwargs: dict[str, Any] = {"raw": raw}
        float_fields = {
            "embedding_scale",
            "dropout",
            "confidence_dropout",
            "sidechain_loss_weight",
            "backbone_loss_weight",
            "max_radius",
            "receptor_radius",
            "rec_distance_expansion_max",
            "atom_radius",
            "cross_max_distance",
            "cross_cutoff_weight",
            "cross_cutoff_bias",
            "crop_beyond",
            "pocket_buffer",
            "pocket_cutoff",
            "tr_sigma_min",
            "tr_sigma_max",
            "rot_sigma_min",
            "rot_sigma_max",
            "tor_sigma_min",
            "tor_sigma_max",
        }
        for key in known:
            if key in raw:
                val = raw[key]
                if val is not None and key in float_fields:
                    val = float(val)
                elif key == "sc_rmsd_classification_cutoff" and val is not None:
                    if isinstance(val, list):
                        val = [float(x) for x in val]
                    elif isinstance(val, (int, float)) and not isinstance(val, bool):
                        val = float(val)
                kwargs[key] = val

        # Alias: legacy `all_atom` -> canonical `all_atoms`
        if ("all_atoms" not in raw or raw["all_atoms"] is None) and raw.get("all_atom") is not None:
            kwargs["all_atoms"] = bool(raw["all_atom"])
        elif kwargs.get("all_atoms") is None and "all_atoms" in kwargs:
            del kwargs["all_atoms"]

        # Alias: `rec_max_radius` -> `rec_distance_expansion_max` (upstream get_model() default 30.0)
        if (
            "rec_distance_expansion_max" not in raw or raw["rec_distance_expansion_max"] is None
        ):
            if raw.get("rec_max_radius") is not None:
                kwargs["rec_distance_expansion_max"] = float(raw["rec_max_radius"])
            elif "rec_distance_expansion_max" in kwargs:
                del kwargs["rec_distance_expansion_max"]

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

        Runtime inference always enforces ``allow_unsafe_yaml=False`` (strict
        ``yaml.safe_load``, enforced by ``load_model_parameters``). Passing
        ``allow_unsafe_yaml=True`` is a convert-only opt-in intended exclusively for
        ``diffdock_mlx.convert`` when reading legacy upstream PyTorch YAML files that
        contain non-safe tags such as ``!!python/tuple``.

        :param path: Path to the YAML parameter file.
        :param allow_unsafe_yaml: Convert-only opt-in: if ``True``, fall back to
            ``yaml.full_load`` when non-safe YAML tags (e.g. ``!!python/tuple``) are
            present; defaults to ``False`` (strict ``yaml.safe_load``).
        :return: Parsed :class:`ModelConfig` instance.
        :raises FileNotFoundError: If ``path`` does not exist.
        :raises TypeError: If the YAML document is not a mapping.
        """
        yml_path = Path(path).expanduser()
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
                f"Expected YAML mapping in {yml_path}, got {loaded.__class__.__name__}"
            )
        return cls.from_dict(loaded)


_MODEL_CONFIG_PUBLIC_KEYS: frozenset[str] = frozenset(
    {f.name for f in fields(ModelConfig) if f.name != "raw"}
    | {
        "all_atom",
        "batch_norm",
        "fixed_knn_radius_graph",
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
    :param allow_unsafe_yaml: Convert-only opt-in: if ``True``, allow non-safe YAML tags via
        ``yaml.full_load`` (runtime inference always uses ``False``).
    :return: Parsed :class:`ModelConfig` instance.
    :raises FileNotFoundError: If the YAML file cannot be found.
    """
    target = Path(path).expanduser()
    if target.is_dir():
        target = target / "model_parameters.yml"
    return ModelConfig.from_yaml(target, allow_unsafe_yaml=allow_unsafe_yaml)


__all__ = [
    "POCKET_DEFAULT_INFERENCE_ARGS",
    "REDOCK_PB_MODES",
    "SUPPORTED_LIGAND_SUFFIXES",
    "VALID_DOCKING_TYPES",
    "VALID_PB_FILTERS",
    "VALID_PB_MODES",
    "VALID_VINA_SCORING_FUNCTIONS",
    "InferenceConfig",
    "ModelConfig",
    "load_bundled_default_inference_args",
    "load_inference_config",
    "load_model_config",
    "merge_inference_config",
    "resolve_lm_config",
]
