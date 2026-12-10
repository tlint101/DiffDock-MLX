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
import json
import re
import shutil
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import save_file

from diffdock_mlx.config import load_model_config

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
        "atom_edge_embedding",
        "lr_edge_embedding",
        "ar_edge_embedding",
        "la_edge_embedding",
        "confidence_predictor",
        "atom_confidence_predictor",
        "affinity_predictor",
    }
)

_NON_PARAM_BUFFER_SUFFIXES = (
    ".running_mean",
    ".running_var",
    ".num_batches_tracked",
    ".tp.output_mask",
    "distance_expansion.offset",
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


def is_stripped_pt_buffer(key: str) -> bool:
    """Return ``True`` for PyTorch/e3nn buffers omitted from MLX safetensors weights."""
    return (
        key.endswith(
            (
                ".num_batches_tracked",
                ".tp.weight",
                ".tp.output_mask",
                "distance_expansion.offset",
            )
        )
        or ".tp._compiled_main_left_right." in key
        or key.startswith("final_tp_tor.")
    )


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
    if key.endswith(_NON_PARAM_BUFFER_SUFFIXES):
        return False
    if ".tp._compiled_main_left_right." in key or key.startswith("final_tp_tor."):
        return False
    return not (key.endswith(".tp.weight") and int(tensor.numel()) == 0)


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
    key_map_fn: Callable[[str], str | None] = pt_key_to_mlx_key,
    tp_perm_map: Mapping[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Convert PyTorch tensors into contiguous FP32 NumPy arrays keyed for MLX."""
    out: dict[str, np.ndarray] = {}
    for pt_key, tensor in pt_state.items():
        if pt_key.endswith(".num_batches_tracked"):
            continue
        mlx_key = key_map_fn(pt_key)
        if mlx_key is None:
            continue

        arr = np.ascontiguousarray(tensor.detach().cpu().float().numpy(), dtype=np.float32)

        if tp_perm_map and mlx_key in tp_perm_map:
            perm = tp_perm_map[mlx_key]
            arr = np.ascontiguousarray(arr[perm], dtype=np.float32)

        out[mlx_key] = arr
    return out


def detect_model_role(
    params: Mapping[str, Any],
    *,
    role: str = "auto",
    pt_state: Mapping[str, Any] | None = None,
) -> str:
    """Resolve checkpoint role as ``"score"`` or ``"confidence"``."""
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
        or bool(params.get("rmsd_prediction", False))
        or (bool(params.get("all_atoms", False)) and params.get("num_prot_emb_layers") is None)
    ):
        return "confidence"
    return "score"


def _validate_supported_config(params: Mapping[str, Any], role: str) -> None:
    if bool(params.get("include_miscellaneous_atoms", False)):
        raise ValueError("Unsupported DiffDock config flag: include_miscellaneous_atoms=True")
    if role == "confidence":
        if int(params.get("parallel", 1)) != 1:
            raise ValueError(
                f"Unsupported confidence config: parallel={params.get('parallel')} (only 1 supported)"
            )
        if bool(params.get("affinity_prediction", False)):
            raise ValueError("Unsupported confidence config flag: affinity_prediction=True")
    else:
        if bool(params.get("all_atoms", False)):
            raise ValueError(
                "Score model with all_atoms=True (AAModel) is not supported; "
                "DiffDock-L score checkpoints use coarse-grained CGModel (all_atoms=False)."
            )
        if (
            float(params.get("sidechain_loss_weight", 0.0) or 0.0) > 0.0
            or float(params.get("backbone_loss_weight", 0.0) or 0.0) > 0.0
        ):
            raise ValueError("Unsupported score config: sidechain/backbone prediction heads")


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of ``path`` in 1 MiB chunks."""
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
    model_cls: type[Any] | None = None,
    key_map_fn: Callable[[str], str | None] = pt_key_to_mlx_key,
    tp_perm_map: Mapping[str, np.ndarray] | None = None,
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
    :param model_cls: Optional explicit MLX model class for verification.
    :param key_map_fn: Key remapping function from PyTorch keys to MLX keys.
    :param tp_perm_map: Optional tensor-product weight permutation map per MLX key.
    :param use_ema: Apply ``ema_weights`` when converting wrapped training checkpoints.
    :param allow_unsafe_pickle: Allow ``weights_only=False`` and ``yaml.full_load`` for legacy files.
    :param verify_mlx: If ``True``, instantiate and strict-load the converted weights in MLX.
    :return: Tuple ``(safetensors_path, manifest_dict)``.
    :raises FileNotFoundError: If ``pt_path`` or ``params_yml`` does not exist.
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

    params = load_model_config(cfg_file, allow_unsafe_yaml=allow_unsafe_pickle)
    raw_ckpt = torch.load(
        str(pt_file),
        map_location="cpu",
        weights_only=(not allow_unsafe_pickle),
    )
    pt_state = extract_state_dict(raw_ckpt, use_ema=use_ema)
    resolved_role = detect_model_role(params, role=role, pt_state=pt_state)
    _validate_supported_config(params, resolved_role)

    if model_cls is None:
        if resolved_role == "score":
            from diffdock_mlx.nn.score_model import DiffDockScoreModel

            model_cls = DiffDockScoreModel
        else:
            from diffdock_mlx.nn.confidence_model import DiffDockConfidenceModel

            model_cls = DiffDockConfidenceModel

    mlx_arrays = remap_state_dict(pt_state, key_map_fn=key_map_fn, tp_perm_map=tp_perm_map)

    dst_dir.mkdir(parents=True, exist_ok=True)
    st_path = dst_dir / "model.safetensors"
    save_file(mlx_arrays, str(st_path))

    dst_cfg = dst_dir / "model_parameters.yml"
    if cfg_file.resolve() != dst_cfg.resolve():
        shutil.copy2(cfg_file, dst_cfg)

    if verify_mlx:
        import mlx.core as mx

        model = model_cls.from_config(params)
        loaded = mx.load(str(st_path))
        if not isinstance(loaded, dict):
            raise TypeError(f"Unexpected mx.load result type: {type(loaded).__name__}")
        model.load_weights(list(loaded.items()), strict=True)
        model.eval()

    meta: dict[str, Any] = {
        "source_ckpt": pt_file.name,
        "model_class": model_cls.__name__,
        "role": resolved_role,
        "num_tensors": len(mlx_arrays),
        "num_params": int(sum(arr.size for arr in mlx_arrays.values())),
        "dtype": "float32",
        "sha256": sha256_file(st_path),
    }
    (dst_dir / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return st_path, meta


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
    Convert a paired ``score_model/`` + ``confidence_model/`` PyTorch workdir.

    :param workdir: Root directory containing ``score_model/`` and ``confidence_model/``.
    :param out_dir: Output root directory for converted MLX bundles.
    :param score_ckpt: Optional explicit score checkpoint filename inside ``score_model/``.
    :param confidence_ckpt: Optional explicit confidence checkpoint filename inside ``confidence_model/``.
    :param use_ema: Apply ``ema_weights`` from wrapped checkpoints when present.
    :param allow_unsafe_pickle: Allow ``weights_only=False`` and ``yaml.full_load``.
    :param verify_mlx: If ``True``, strict-load converted weights in MLX for verification.
    :return: Dictionary mapping ``"score_model"`` and ``"confidence_model"`` to manifest dicts.
    :raises FileNotFoundError: If required subdirectories or checkpoints cannot be found.
    """
    _require_torch()
    src_root = Path(workdir).expanduser()
    dst_root = Path(out_dir).expanduser()

    score_src_dir = src_root / "score_model"
    conf_src_dir = src_root / "confidence_model"
    if not score_src_dir.is_dir():
        raise FileNotFoundError(f"Missing score_model/ directory under {src_root}")
    if not conf_src_dir.is_dir():
        raise FileNotFoundError(f"Missing confidence_model/ directory under {src_root}")

    score_pt = _find_checkpoint(
        score_src_dir,
        score_ckpt,
        ("best_ema_inference_epoch_model.pt", "best_ema_model.pt", "best_model.pt", "last_model.pt"),
    )
    conf_pt = _find_checkpoint(
        conf_src_dir,
        confidence_ckpt,
        ("best_model_epoch75.pt", "best_model.pt", "last_model.pt"),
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
    _, conf_meta = convert_single_checkpoint(
        conf_pt,
        conf_src_dir / "model_parameters.yml",
        dst_root / "confidence_model",
        role="confidence",
        use_ema=use_ema,
        allow_unsafe_pickle=allow_unsafe_pickle,
        verify_mlx=verify_mlx,
    )
    return {"score_model": score_meta, "confidence_model": conf_meta}


def build_arg_parser() -> argparse.ArgumentParser:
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
        help="Batch mode: directory containing score_model/ and confidence_model/ subdirectories.",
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
        default="auto",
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
        help="Opt-in to torch.load(..., weights_only=False) for checkpoints with pickled metadata.",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        default=False,
        help="Skip post-conversion strict=True MLX load verification.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.workdir is None and args.ckpt is None:
        parser.error("Provide either --workdir (paired bundle) or --ckpt (single checkpoint).")
    if args.workdir is not None and args.ckpt is not None:
        parser.error("Pass either --workdir or --ckpt, not both.")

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
            cfg_path = args.config if args.config is not None else args.ckpt.parent / "model_parameters.yml"
            st_path, meta = convert_single_checkpoint(
                args.ckpt,
                cfg_path,
                args.out,
                role=args.role,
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
    "extract_state_dict",
    "is_stripped_pt_buffer",
    "main",
    "pt_key_to_mlx_key",
    "remap_state_dict",
    "sha256_file",
]

if __name__ == "__main__":
    main()
