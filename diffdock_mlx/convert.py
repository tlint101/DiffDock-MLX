"""Config-driven PyTorch (.pt) -> MLX (.safetensors) checkpoint converter.

Exposed via the ``diffdock-mlx-convert`` console entry point.

PyTorch is imported **lazily** only when conversion is invoked, preserving the
zero-PyTorch runtime guarantee for inference users. Install the optional extra
via ``pip install "diffdock-mlx[convert]"`` to convert upstream or user-trained
DiffDock checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import re
import sys
import tempfile
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from safetensors.numpy import save_file

from diffdock_mlx.config import ModelConfig, load_model_config

_TOP_LEVEL_SEQUENTIALS = frozenset(
    {
        "lig_edge_embedding",
        "rec_edge_embedding",
        "rec_sigma_embedding",
        "cross_edge_embedding",
        "center_edge_embedding",
        "tr_final_layer",
        "rot_final_layer",
        "final_edge_embedding",
        "tor_final_layer",
        "sidechain_final_edge_embedding",
        "sc_tor_final_layer",
        "atom_edge_embedding",
        "lr_edge_embedding",
        "ar_edge_embedding",
        "la_edge_embedding",
        "confidence_predictor",
        "atom_confidence_predictor",
        "affinity_predictor",
    }
)

_RIGID_SIDECHAIN_PREFIXES = (
    "sidechain_final_edge_embedding.",
    "sc_tor_bond_conv.",
    "sc_tor_final_layer.",
    "final_tp_sc_tor.",
)

_E3NN_COMPILED_TP_SUBSTR = ".tp._compiled_main_left_right."
_STRIPPED_TP_PREFIXES = ("final_tp_tor.", "final_tp_sc_tor.")
_TP_WEIGHT_SUFFIX = ".tp.weight"

_STRIPPED_COMMON_BUFFER_SUFFIXES = (
    ".num_batches_tracked",
    ".tp.output_mask",
    "distance_expansion.offset",
)
_STRIPPED_PT_BUFFER_SUFFIXES = (*_STRIPPED_COMMON_BUFFER_SUFFIXES, _TP_WEIGHT_SUFFIX)
_NON_PARAM_BUFFER_SUFFIXES = (
    ".running_mean",
    ".running_var",
    *_STRIPPED_COMMON_BUFFER_SUFFIXES,
)

_MULTI_FC_RE = re.compile(r"^(.+\.fc\.\d+)\.(\d+\..+)$")
_SINGLE_FC_RE = re.compile(r"^(.+\.fc)\.(\d+\..+)$")


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required only for checkpoint conversion. "
            'Install the optional extra via: pip install "diffdock-mlx[convert]"'
        ) from exc
    return torch


def _is_e3nn_internal_tp_key(key: str) -> bool:
    """Return ``True`` for non-parameter ``e3nn`` compiled tensor-product buffer keys."""
    return _E3NN_COMPILED_TP_SUBSTR in key or key.startswith(_STRIPPED_TP_PREFIXES)


def is_stripped_pt_buffer(key: str) -> bool:
    """
    Return ``True`` for PyTorch/``e3nn`` buffers omitted from MLX safetensors weights.

    :param key: Raw parameter or buffer key from a PyTorch ``state_dict``.
    :return: ``True`` if ``key`` is a non-learned buffer that should be stripped.
    """
    return key.endswith(_STRIPPED_PT_BUFFER_SUFFIXES) or _is_e3nn_internal_tp_key(key)


def is_unused_sidechain_key(key: str) -> bool:
    """
    Return ``True`` for unused sidechain-torsion keys stripped on rigid score conversion.

    Matches learned tensors and ``e3nn`` buffers belonging to the sidechain torsion
    head (``sidechain_final_edge_embedding.*``, ``sc_tor_bond_conv.*``,
    ``sc_tor_final_layer.*``, and ``final_tp_sc_tor.*``) that upstream all-atom
    pocket score checkpoints (e.g. OPIG ``DD_Pocket_RL_score_model.pt``) may still
    carry even when configured for rigid inference (``flexible_sidechains=False``,
    ``sidechain_loss_weight=0``; score configs with ``flexible_sidechains=True``
    are rejected by ``_validate_supported_config``).

    :param key: Raw parameter or buffer key from a PyTorch ``state_dict``.
    :return: ``True`` if ``key`` belongs to the unused sidechain torsion branch.
    """
    return key.startswith(_RIGID_SIDECHAIN_PREFIXES)


def pt_key_to_mlx_key(pt_key: str) -> str | None:
    """
    Map an upstream PyTorch DiffDock ``state_dict`` key to its MLX module tree key.

    :param pt_key: Parameter or buffer key from a PyTorch DiffDock ``state_dict``.
    :return: Remapped MLX parameter key, or ``None`` for non-parameter PyTorch / ``e3nn``
        buffers that should be stripped before writing ``model.safetensors``.
    """
    if is_stripped_pt_buffer(pt_key):
        return None

    parts = pt_key.split(".")
    if parts[0] in _TOP_LEVEL_SEQUENTIALS and len(parts) >= 3 and parts[1].isdigit():
        return f"{parts[0]}.layers.{'.'.join(parts[1:])}"

    m_multi = _MULTI_FC_RE.match(pt_key)
    if m_multi:
        return f"{m_multi.group(1)}.layers.{m_multi.group(2)}"

    m_single = _SINGLE_FC_RE.match(pt_key)
    if m_single:
        return f"{m_single.group(1)}.layers.{m_single.group(2)}"

    return pt_key


def _is_trainable_ema_key(key: str, tensor: Any) -> bool:
    """Match upstream ``[p for p in model.parameters() if p.requires_grad]``."""
    if key.endswith(_NON_PARAM_BUFFER_SUFFIXES) or _is_e3nn_internal_tp_key(key):
        return False
    return not (key.endswith(_TP_WEIGHT_SUFFIX) and int(tensor.numel()) == 0)


def _overlay_ema_list(base_state: Mapping[str, Any], shadow_params: list[Any]) -> dict[str, Any]:
    merged = dict(base_state)
    param_keys = [k for k, v in merged.items() if _is_trainable_ema_key(k, v)]
    if len(param_keys) != len(shadow_params):
        raise ValueError(
            f"EMA shadow_params length ({len(shadow_params)}) != trainable parameter key "
            f"count ({len(param_keys)}). Pass --no-ema to load raw 'model' weights instead."
        )
    for key, ema_tensor in zip(param_keys, shadow_params, strict=True):
        if tuple(merged[key].shape) != tuple(ema_tensor.shape):
            raise ValueError(
                f"EMA shape mismatch for {key!r}: model={tuple(merged[key].shape)} "
                f"vs ema={tuple(ema_tensor.shape)}"
            )
        merged[key] = ema_tensor
    return merged


def extract_state_dict(raw_ckpt: Any, *, use_ema: bool = True) -> dict[str, Any]:
    """
    Extract a flat ``dict[str, torch.Tensor]`` from raw or wrapped DiffDock checkpoints.

    Supports finalized raw ``state_dict`` files (``best_ema_inference_epoch_model.pt``,
    ``best_model_epoch75.pt``, ``best_model.pt``), wrapped training checkpoints
    (``last_model.pt`` with ``ema_weights.shadow_params``), and wrapped dicts under
    ``"ema_weights"``, ``"model"``, or ``"state_dict"``.

    :param raw_ckpt: Loaded PyTorch checkpoint object (mapping of tensors or wrapper dict).
    :param use_ema: If ``True``, overlay ``ema_weights`` onto model parameters when present.
    :return: Flat mapping of parameter names to ``torch.Tensor`` values.
    :raises TypeError: If ``raw_ckpt`` is not a mapping or contains non-tensor entries.
    :raises ValueError: If EMA shadow weights are malformed or incompatible with model weights.
    """
    torch = _require_torch()
    if not isinstance(raw_ckpt, Mapping):
        raise TypeError(f"Expected checkpoint mapping, got {type(raw_ckpt).__name__}")

    extracted: dict[str, Any] | None = None

    if use_ema and "ema_weights" in raw_ckpt and raw_ckpt["ema_weights"] is not None:
        ema = raw_ckpt["ema_weights"]
        if isinstance(ema, Mapping) and "shadow_params" in ema:
            if "model" not in raw_ckpt or not isinstance(raw_ckpt["model"], Mapping):
                raise ValueError(
                    "Wrapped checkpoint has 'ema_weights.shadow_params' without companion "
                    "'model' state_dict."
                )
            extracted = _overlay_ema_list(raw_ckpt["model"], list(ema["shadow_params"]))
        elif isinstance(ema, list | tuple):
            if "model" not in raw_ckpt or not isinstance(raw_ckpt["model"], Mapping):
                raise ValueError(
                    "Wrapped checkpoint has list 'ema_weights' without companion 'model' state_dict."
                )
            extracted = _overlay_ema_list(raw_ckpt["model"], list(ema))
        elif isinstance(ema, Mapping):
            base = dict(raw_ckpt["model"]) if isinstance(raw_ckpt.get("model"), Mapping) else {}
            base.update(ema)
            extracted = base
        else:
            raise TypeError(f"Unsupported 'ema_weights' container type: {type(ema).__name__}")

    if extracted is None:
        for wrapper_key in ("model", "state_dict"):
            candidate = raw_ckpt.get(wrapper_key)
            if isinstance(candidate, Mapping):
                extracted = dict(candidate)
                break

    if extracted is None:
        extracted = dict(raw_ckpt)

    non_tensors = [k for k, v in extracted.items() if not isinstance(v, torch.Tensor)]
    if non_tensors:
        preview = ", ".join(repr(k) for k in non_tensors[:5])
        raise TypeError(
            f"Extracted state_dict contains {len(non_tensors)} non-Tensor entries "
            f"(e.g. {preview})."
        )
    return extracted


def remap_state_dict(
    pt_state: Mapping[str, Any],
    *,
    strip_sidechain: bool = False,
) -> dict[str, np.ndarray]:
    """
    Convert PyTorch tensors into contiguous FP32 NumPy arrays keyed for MLX.

    :param pt_state: PyTorch ``state_dict`` mapping parameter names to tensors.
    :param strip_sidechain: When ``True``, strip unused flexible-sidechain tensors
        (:func:`is_unused_sidechain_key`) for rigid all-atom pocket score models.
    :return: Dictionary mapping MLX parameter keys to contiguous FP32 NumPy arrays.
    """
    out: dict[str, np.ndarray] = {}
    for pt_key, tensor in pt_state.items():
        if strip_sidechain and is_unused_sidechain_key(pt_key):
            continue
        mlx_key = pt_key_to_mlx_key(pt_key)
        if mlx_key is None:
            continue

        out[mlx_key] = np.ascontiguousarray(
            tensor.detach().cpu().float().numpy(), dtype=np.float32
        )
    return out


def _is_all_atoms_config(params: Mapping[str, Any]) -> bool:
    """Return ``True`` when ``params`` specifies an all-atom model (``all_atoms`` / ``all_atom``)."""
    raw_all_atoms = params.get("all_atoms")
    if raw_all_atoms is not None:
        return bool(raw_all_atoms)
    return bool(params.get("all_atom", False))


def _model_class_spec(role: str, params: Mapping[str, Any]) -> tuple[str, str]:
    """
    Return ``(module_name, class_name)`` for the target MLX model without importing it.

    :param role: Resolved checkpoint role (``"score"`` or ``"confidence"``).
    :param params: Parsed ``model_parameters.yml`` mapping or :class:`ModelConfig`.
    :return: Pair ``(module_path, class_name)``.
    :raises ValueError: If ``role`` is neither ``"score"`` nor ``"confidence"``.
    """
    if role == "score":
        if _is_all_atoms_config(params):
            return "diffdock_mlx.nn.pocket_score_model", "DiffDockAllAtomScoreModel"
        return "diffdock_mlx.nn.score_model", "DiffDockScoreModel"
    if role == "confidence":
        return "diffdock_mlx.nn.confidence_model", "DiffDockConfidenceModel"
    raise ValueError(f"Unsupported model role {role!r}; expected 'score' or 'confidence'.")


def _resolve_model_class(role: str, params: Mapping[str, Any]) -> type[Any]:
    """
    Lazily import and return the MLX model class for ``(role, params)``.

    Deferred so ``verify_mlx=False`` conversions never import ``mlx.core`` or MLX models.

    :param role: Resolved checkpoint role (``"score"`` or ``"confidence"``).
    :param params: Parsed ``model_parameters.yml`` mapping or :class:`ModelConfig`.
    :return: Corresponding MLX model class.
    :raises ValueError: If ``role`` is neither ``"score"`` nor ``"confidence"``.
    """
    module_name, class_name = _model_class_spec(role, params)
    return getattr(importlib.import_module(module_name), class_name)


def _sanitize_yaml_key(key: Any) -> Any:
    """Convert a YAML mapping key into a ``yaml.safe_dump``-compatible scalar."""
    sanitized = sanitize_yaml_data(key)
    if sanitized is None or isinstance(sanitized, (bool, int, float, str)):
        return sanitized
    return str(sanitized)


def sanitize_yaml_data(value: Any) -> Any:
    """
    Recursively convert Python/NumPy/Path values into ``yaml.safe_dump``-safe primitives.

    Converts ``tuple`` / ``set`` / ``frozenset`` / ``np.ndarray`` to ``list``,
    ``os.PathLike`` to ``str``, ``np.generic`` scalars to native Python scalars,
    and ``Enum`` values to their underlying primitives so exported
    ``model_parameters.yml`` files never contain unsafe ``!!python/*`` YAML tags.

    :param value: Arbitrary value loaded from an upstream ``model_parameters.yml``.
    :return: Pure primitive/container value safe for ``yaml.safe_dump`` and ``yaml.safe_load``.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, Enum):
        return sanitize_yaml_data(value.value)
    if isinstance(value, np.generic):
        return sanitize_yaml_data(value.item())
    if isinstance(value, np.ndarray):
        return [sanitize_yaml_data(item) for item in value.tolist()]
    if isinstance(value, os.PathLike):
        return str(os.fspath(value))
    if isinstance(value, (int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {_sanitize_yaml_key(k): sanitize_yaml_data(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_yaml_data(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [sanitize_yaml_data(item) for item in sorted(value, key=repr)]
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _write_sanitized_model_config(
    raw_params: Mapping[str, Any],
    out_path: Path,
    *,
    already_sanitized: bool = False,
) -> ModelConfig:
    """
    Serialize ``raw_params`` via ``yaml.safe_dump`` and verify safe YAML round-trip loading.

    :param raw_params: Mapping of model hyperparameters to serialize.
    :param out_path: Destination ``model_parameters.yml`` file path.
    :param already_sanitized: Set ``True`` when ``raw_params`` was already processed by
        :func:`sanitize_yaml_data` to skip redundant recursive sanitization.
    :return: Round-trip verified :class:`ModelConfig` loaded with ``allow_unsafe_yaml=False``.
    """
    payload = dict(raw_params) if already_sanitized else sanitize_yaml_data(dict(raw_params))
    dumped = yaml.safe_dump(payload, sort_keys=True)
    out_path.write_text(dumped, encoding="utf-8")
    return load_model_config(out_path, allow_unsafe_yaml=False)


def detect_model_role(
    params: Mapping[str, Any],
    *,
    role: str = "auto",
    pt_state: Mapping[str, Any] | None = None,
) -> str:
    """
    Resolve checkpoint role as ``"score"`` or ``"confidence"``.

    When ``role == "auto"``, inspects ``pt_state`` keys first
    (``confidence_predictor.*`` vs. ``tr_final_layer.*`` / ``rot_final_layer.*`` /
    ``final_conv.*``) and falls back to explicit confidence config keys
    (``confidence_mode``, ``rmsd_classification_cutoff``,
    ``sc_rmsd_classification_cutoff``, ``rmsd_prediction``) so all-atom pocket
    score models (``all_atoms=True`` / ``all_atom=True``) are never misclassified
    as confidence models.

    :param params: Parsed ``model_parameters.yml`` mapping or :class:`ModelConfig`.
    :param role: Explicit role override (``"auto"``, ``"score"``, or ``"confidence"``).
    :param pt_state: Optional PyTorch ``state_dict`` mapping for key-based role detection.
    :return: Resolved role string (``"score"`` or ``"confidence"``).
    :raises ValueError: If ``role`` is not one of ``"auto"``, ``"score"``, or ``"confidence"``.
    """
    role_norm = role.strip().lower()
    if role_norm in ("score", "confidence"):
        return role_norm
    if role_norm != "auto":
        raise ValueError(f"Invalid --role {role!r}; expected 'auto', 'score', or 'confidence'.")

    if pt_state is not None:
        if any(k.startswith("confidence_predictor.") for k in pt_state):
            return "confidence"
        if any(k.startswith(("tr_final_layer.", "rot_final_layer.", "final_conv.")) for k in pt_state):
            return "score"

    if bool(params.get("confidence_mode", False)):
        return "confidence"
    if (
        params.get("rmsd_classification_cutoff") is not None
        or params.get("sc_rmsd_classification_cutoff") is not None
        or bool(params.get("rmsd_prediction", False))
    ):
        return "confidence"
    return "score"


def _validate_supported_config(params: Mapping[str, Any], role: str) -> None:
    """
    Validate that ``params`` uses only model flags supported by DiffDock-MLX.

    Permits rigid all-atom pocket score models (``all_atoms=True`` / ``all_atom=True``
    with ``flexible_sidechains=False`` and ``sidechain_loss_weight == 0``), including
    ``include_miscellaneous_atoms=True`` for all-atom models, while rejecting
    coarse-grained ``include_miscellaneous_atoms=True``, flexible-sidechain score
    configs, backbone prediction heads, ``parallel != 1``, and ``affinity_prediction=True``.

    :param params: Parsed ``model_parameters.yml`` mapping or :class:`ModelConfig`.
    :param role: Resolved checkpoint role (``"score"`` or ``"confidence"``).
    :raises ValueError: If ``params`` enables an unsupported upstream architecture flag.
    """
    is_all_atoms = _is_all_atoms_config(params)
    if bool(params.get("include_miscellaneous_atoms", False)) and not is_all_atoms:
        raise ValueError(
            "Unsupported DiffDock config flag: include_miscellaneous_atoms=True "
            "(only supported for all_atoms=True models)."
        )
    if int(params.get("parallel", 1)) != 1:
        raise ValueError(
            f"Unsupported {role} config: parallel={params.get('parallel')} (only 1 supported)"
        )
    if role == "confidence":
        if bool(params.get("affinity_prediction", False)):
            raise ValueError("Unsupported confidence config flag: affinity_prediction=True")
    else:
        if bool(params.get("flexible_sidechains", False)):
            raise ValueError(
                "Unsupported score config flag: flexible_sidechains=True "
                "(only rigid score models are supported)."
            )
        if (
            float(params.get("sidechain_loss_weight", 0.0) or 0.0) > 0.0
            or float(params.get("backbone_loss_weight", 0.0) or 0.0) > 0.0
        ):
            raise ValueError("Unsupported score config: sidechain/backbone prediction heads")


def sha256_file(path: Path) -> str:
    """
    Compute the hex SHA-256 digest of ``path`` in 1 MiB chunks.

    :param path: File path to hash.
    :return: Lowercase hexadecimal SHA-256 digest string.
    """
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert_single_checkpoint(
    pt_path: str | Path,
    params_yml: str | Path,
    out_dir: str | Path,
    *,
    role: str = "auto",
    use_ema: bool = True,
    allow_unsafe_pickle: bool = False,
    verify_mlx: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """
    Convert one PyTorch DiffDock ``.pt`` + ``model_parameters.yml`` into an MLX bundle.

    :param pt_path: Path to input PyTorch ``.pt`` checkpoint.
    :param params_yml: Path to companion ``model_parameters.yml`` file.
    :param out_dir: Destination directory for ``model.safetensors``, YAML, and ``manifest.json``.
    :param role: Model role (``"auto"``, ``"score"``, or ``"confidence"``).
    :param use_ema: Apply ``ema_weights`` when converting wrapped training checkpoints.
    :param allow_unsafe_pickle: Opt-in to ``torch.load(..., weights_only=False)`` and
        ``yaml.full_load`` fallback for legacy PyTorch checkpoints and YAML metadata
        (conversion only; never used at runtime).
    :param verify_mlx: If ``True``, instantiate and strict-load the converted weights in MLX.
    :return: Tuple ``(safetensors_path, manifest_dict)``.
    :raises FileNotFoundError: If ``pt_path`` or ``params_yml`` does not exist.
    :raises NotADirectoryError: If ``out_dir`` exists and is not a directory.
    :raises ValueError: If the model configuration uses unsupported upstream flags.
    """
    torch = _require_torch()

    pt_file = Path(pt_path).expanduser()
    cfg_file = Path(params_yml).expanduser()
    dst_dir = Path(out_dir).expanduser()
    if not pt_file.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {pt_file}")
    if not cfg_file.is_file():
        raise FileNotFoundError(f"Model config file not found: {cfg_file}")
    if dst_dir.exists() and not dst_dir.is_dir():
        raise NotADirectoryError(f"Output path exists and is not a directory: {dst_dir}")

    raw_params = load_model_config(cfg_file, allow_unsafe_yaml=allow_unsafe_pickle)
    sanitized_raw = sanitize_yaml_data(raw_params.raw)
    params = ModelConfig.from_dict(sanitized_raw)
    raw_ckpt = torch.load(
        str(pt_file),
        map_location="cpu",
        weights_only=(not allow_unsafe_pickle),
    )
    pt_state = extract_state_dict(raw_ckpt, use_ema=use_ema)
    resolved_role = detect_model_role(params, role=role, pt_state=pt_state)
    _validate_supported_config(params, resolved_role)

    _, model_class_name = _model_class_spec(resolved_role, params)
    strip_sidechain = resolved_role == "score" and _is_all_atoms_config(params)
    mlx_arrays = remap_state_dict(pt_state, strip_sidechain=strip_sidechain)

    stage_parent = dst_dir if dst_dir.is_dir() else dst_dir.resolve().parent
    stage_parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".convert_tmp_", dir=str(stage_parent)) as tmp_dir:
        stage_dir = Path(tmp_dir)
        staged_st = stage_dir / "model.safetensors"
        save_file(mlx_arrays, str(staged_st))

        staged_cfg = stage_dir / "model_parameters.yml"
        verified_params = _write_sanitized_model_config(
            sanitized_raw, staged_cfg, already_sanitized=True
        )

        if verify_mlx:
            import mlx.core as mx

            mlx_model_cls = _resolve_model_class(resolved_role, verified_params)
            model = mlx_model_cls.from_config(verified_params)
            loaded = mx.load(str(staged_st))
            if not isinstance(loaded, dict):
                raise TypeError(
                    f"Unexpected mx.load result type: {loaded.__class__.__name__}"
                )
            model.load_weights(list(loaded.items()), strict=True)
            model.eval()

        meta: dict[str, Any] = {
            "source_ckpt": pt_file.name,
            "model_class": model_class_name,
            "role": resolved_role,
            "num_tensors": len(mlx_arrays),
            "num_params": int(sum(arr.size for arr in mlx_arrays.values())),
            "dtype": "float32",
            "sha256": sha256_file(staged_st),
        }
        (stage_dir / "manifest.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )

        dst_dir.mkdir(parents=True, exist_ok=True)
        for name in ("model.safetensors", "model_parameters.yml", "manifest.json"):
            os.replace(stage_dir / name, dst_dir / name)

    return dst_dir / "model.safetensors", meta


def _find_checkpoint(model_dir: Path, explicit_name: str | None, candidates: tuple[str, ...]) -> Path:
    if explicit_name:
        p = model_dir / explicit_name
        if not p.is_file():
            raise FileNotFoundError(f"Requested checkpoint not found: {p}")
        return p
    for name in candidates:
        p = model_dir / name
        if p.is_file():
            return p
    pts = sorted(model_dir.glob("*.pt"))
    if len(pts) == 1:
        return pts[0]
    raise FileNotFoundError(
        f"Could not locate checkpoint in {model_dir} (checked {candidates}; found {[p.name for p in pts]})."
    )


def convert_workdir(
    workdir: str | Path,
    out_dir: str | Path,
    *,
    score_ckpt: str | None = None,
    confidence_ckpt: str | None = None,
    use_ema: bool = True,
    allow_unsafe_pickle: bool = False,
    verify_mlx: bool = True,
) -> dict[str, dict[str, Any]]:
    """
    Convert a ``score_model/`` (+ optional ``confidence_model/``) PyTorch workdir.

    When ``confidence_model/`` is absent (e.g. score-only ``oxpig/RLDiff`` bundles)
    and ``confidence_ckpt`` is ``None``, converts ``score_model/`` cleanly and
    returns a score-only manifest dictionary ``{"score_model": ...}``.

    :param workdir: Root directory containing ``score_model/`` and optional ``confidence_model/``.
    :param out_dir: Output root directory for converted MLX bundles.
    :param score_ckpt: Optional explicit score checkpoint filename inside ``score_model/``.
    :param confidence_ckpt: Optional explicit confidence checkpoint filename inside ``confidence_model/``.
    :param use_ema: Apply ``ema_weights`` from wrapped checkpoints when present.
    :param allow_unsafe_pickle: Opt-in to ``torch.load(..., weights_only=False)`` and
        ``yaml.full_load`` fallback for legacy PyTorch checkpoints and YAML metadata
        (conversion only; never used at runtime).
    :param verify_mlx: If ``True``, strict-load converted weights in MLX for verification.
    :return: Dictionary mapping ``"score_model"`` (and ``"confidence_model"`` when present)
        to manifest dicts.
    :raises FileNotFoundError: If ``score_model/``, an explicitly requested
        ``confidence_model/``, or required checkpoints cannot be found.
    """
    _require_torch()
    src_root = Path(workdir).expanduser()
    dst_root = Path(out_dir).expanduser()

    score_src_dir = src_root / "score_model"
    conf_src_dir = src_root / "confidence_model"
    if not score_src_dir.is_dir():
        raise FileNotFoundError(f"Missing score_model/ directory under {src_root}")
    has_conf_dir = conf_src_dir.is_dir()
    if not has_conf_dir and confidence_ckpt is not None:
        raise FileNotFoundError(
            f"Missing confidence_model/ directory under {src_root} "
            f"(requested confidence_ckpt={confidence_ckpt!r})."
        )

    score_pt = _find_checkpoint(
        score_src_dir,
        score_ckpt,
        (
            "best_ema_inference_epoch_model.pt",
            "best_ema_model.pt",
            "DD_Pocket_RL_score_model.pt",
            "best_model.pt",
            "last_model.pt",
        ),
    )

    _, score_meta = convert_single_checkpoint(
        score_pt,
        score_src_dir / "model_parameters.yml",
        dst_root / "score_model",
        role="score",
        use_ema=use_ema,
        allow_unsafe_pickle=allow_unsafe_pickle,
        verify_mlx=verify_mlx,
    )
    results: dict[str, dict[str, Any]] = {"score_model": score_meta}

    if has_conf_dir:
        conf_pt = _find_checkpoint(
            conf_src_dir,
            confidence_ckpt,
            ("best_model_epoch75.pt", "best_model.pt", "last_model.pt"),
        )
        _, conf_meta = convert_single_checkpoint(
            conf_pt,
            conf_src_dir / "model_parameters.yml",
            dst_root / "confidence_model",
            role="confidence",
            use_ema=use_ema,
            allow_unsafe_pickle=allow_unsafe_pickle,
            verify_mlx=verify_mlx,
        )
        results["confidence_model"] = conf_meta

    return results


def build_arg_parser() -> argparse.ArgumentParser:
    """
    Build the CLI argument parser for ``diffdock-mlx-convert``.

    :return: Configured :class:`argparse.ArgumentParser` instance.
    """
    parser = argparse.ArgumentParser(
        prog="diffdock-mlx-convert",
        description=(
            "Convert upstream or user-trained PyTorch DiffDock (.pt + model_parameters.yml) "
            "checkpoints into MLX FP32 .safetensors bundles."
        ),
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help=(
            "Batch mode: directory containing score_model/ and optional "
            "confidence_model/ subdirectories."
        ),
    )
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=None,
        help="Single-checkpoint mode: path to PyTorch .pt checkpoint.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Single-checkpoint mode: path to model_parameters.yml (defaults to sibling of --ckpt).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for converted MLX safetensors bundle(s).",
    )
    parser.add_argument(
        "--role",
        choices=("auto", "score", "confidence"),
        default=None,
        help="Model role in single-checkpoint mode (default: auto).",
    )
    parser.add_argument(
        "--score-ckpt",
        type=str,
        default=None,
        help="Optional explicit filename inside <workdir>/score_model/.",
    )
    parser.add_argument(
        "--confidence-ckpt",
        type=str,
        default=None,
        help="Optional explicit filename inside <workdir>/confidence_model/.",
    )
    ema_group = parser.add_mutually_exclusive_group()
    ema_group.add_argument(
        "--use-ema",
        dest="use_ema",
        action="store_true",
        default=True,
        help="Apply ema_weights from wrapped training checkpoints if present (default).",
    )
    ema_group.add_argument(
        "--no-ema",
        dest="use_ema",
        action="store_false",
        help="Ignore ema_weights in wrapped training checkpoints and export raw 'model' weights.",
    )
    parser.add_argument(
        "--allow-unsafe-pickle",
        action="store_true",
        default=False,
        help=(
            "Opt-in to torch.load(..., weights_only=False) and yaml.full_load fallback for "
            "legacy PyTorch checkpoints and YAML metadata (conversion only; never used at runtime)."
        ),
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        default=False,
        help="Skip post-conversion strict=True MLX load verification.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """
    CLI entry point for ``diffdock-mlx-convert``.

    :param argv: Optional argument list (defaults to ``sys.argv[1:]``).
    :raises SystemExit: On invalid CLI flag combinations or runtime conversion errors.
    """
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.workdir is None and args.ckpt is None:
        parser.error("Provide either --workdir (paired bundle) or --ckpt (single checkpoint).")
    if args.workdir is not None and args.ckpt is not None:
        parser.error("Pass either --workdir or --ckpt, not both.")

    if args.workdir is not None:
        bad_flags = [
            flag
            for flag, val in (("--config", args.config), ("--role", args.role))
            if val is not None
        ]
        if bad_flags:
            parser.error(
                f"{' and '.join(bad_flags)} cannot be used with --workdir "
                "(only valid in single-checkpoint --ckpt mode)."
            )
    else:
        bad_flags = [
            flag
            for flag, val in (
                ("--score-ckpt", args.score_ckpt),
                ("--confidence-ckpt", args.confidence_ckpt),
            )
            if val is not None
        ]
        if bad_flags:
            parser.error(
                f"{' and '.join(bad_flags)} cannot be used with --ckpt "
                "(only valid in batch --workdir mode)."
            )

    try:
        if args.workdir is not None:
            results = convert_workdir(
                args.workdir,
                args.out,
                score_ckpt=args.score_ckpt,
                confidence_ckpt=args.confidence_ckpt,
                use_ema=args.use_ema,
                allow_unsafe_pickle=args.allow_unsafe_pickle,
                verify_mlx=(not args.no_verify),
            )
            for name, meta in results.items():
                print(
                    f"[converted] {name}: {meta['model_class']} | "
                    f"{meta['num_tensors']} tensors | {meta['num_params']:,} params | "
                    f"sha256={meta['sha256'][:16]}..."
                )
        else:
            resolved_role = args.role if args.role is not None else "auto"
            cfg_path = (
                args.config
                if args.config is not None
                else args.ckpt.parent / "model_parameters.yml"
            )
            st_path, meta = convert_single_checkpoint(
                args.ckpt,
                cfg_path,
                args.out,
                role=resolved_role,
                use_ema=args.use_ema,
                allow_unsafe_pickle=args.allow_unsafe_pickle,
                verify_mlx=(not args.no_verify),
            )
            print(
                f"[converted] {st_path}: {meta['model_class']} ({meta['role']}) | "
                f"{meta['num_tensors']} tensors | {meta['num_params']:,} params | "
                f"sha256={meta['sha256'][:16]}..."
            )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


__all__ = [
    "build_arg_parser",
    "convert_single_checkpoint",
    "convert_workdir",
    "detect_model_role",
    "is_unused_sidechain_key",
    "main",
    "pt_key_to_mlx_key",
    "sanitize_yaml_data",
    "sha256_file",
]

if __name__ == "__main__":
    main()
