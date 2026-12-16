"""Local and Hugging Face Hub weight loading utilities for DiffDock-MLX.

MLX runtime module: never imports PyTorch.
"""

from __future__ import annotations

import inspect
import os
import re
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from diffdock_mlx.config import InferenceConfig, ModelConfig, load_model_config

DEFAULT_HF_REPO_ID = "Tlint101/DiffDock-MLX"
DEFAULT_HF_REVISION = "main"

HF_REPO_ENV_VAR = "DIFFDOCK_MLX_HF_REPO"
HF_REVISION_ENV_VAR = "DIFFDOCK_MLX_HF_REVISION"
DOWNLOAD_DIR_ENV_VAR = "DIFFDOCK_MLX_DOWNLOAD_DIR"
DEFAULT_DOWNLOAD_DIR = Path("models")

_HF_ALLOW_PATTERNS = ["*.safetensors", "*.yml", "*.yaml", "*.json"]
_HF_BLIND_ALLOW_PATTERNS = [
    "score_model/*",
    "confidence_model/*",
    "*.yml",
    "*.yaml",
    "*.json",
]
_HF_BLIND_IGNORE_PATTERNS = ["pocket/**"]
_HF_POCKET_ALLOW_PATTERNS = ["pocket/**"]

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


def is_offline_mode() -> bool:
    """
    Return ``True`` when ``HF_HUB_OFFLINE`` is enabled in the environment.

    :return: ``True`` if ``HF_HUB_OFFLINE`` is ``"1"``, ``"true"``, or ``"yes"``
        (case-insensitive), otherwise ``False``.
    """
    return os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes"}


def _is_model_leaf_dir(path: Path) -> bool:
    return (path / "model.safetensors").is_file() and (path / "model_parameters.yml").is_file()


def is_esm2_model_dir(path: str | Path) -> bool:
    """
    Return ``True`` when ``path`` contains a complete local ESM-2 checkpoint bundle.

    Checks for ``config.json``, ``vocab.txt``, and ``model.safetensors``.

    :param path: Candidate directory path to inspect.
    :return: ``True`` if all three required ESM-2 files exist under ``path``.
    """
    root = Path(path)
    return (
        (root / "config.json").is_file()
        and (root / "vocab.txt").is_file()
        and (root / "model.safetensors").is_file()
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
    if bundle_dir is not None and is_esm2_model_dir(bundle_dir / "esm2"):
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


def _normalize_docking_type(docking_type: str | None) -> str | None:
    """
    Normalize an optional docking type override to ``"blind"``, ``"pocket"``, or ``None``.

    ``None`` and empty/whitespace-only strings return ``None`` (no override).

    :param docking_type: Optional docking mode string.
    :return: Normalized ``"blind"`` / ``"pocket"`` string, or ``None`` if unset/blank.
    :raises ValueError: If ``docking_type`` is non-empty and neither ``"blind"`` nor ``"pocket"``.
    """
    if docking_type is None:
        return None
    normalized = str(docking_type).strip().lower()
    if not normalized:
        return None
    if normalized not in ("blind", "pocket"):
        raise ValueError(
            f"Unsupported docking type {docking_type!r}; expected 'blind' or 'pocket'."
        )
    return normalized


def _get_docking_type(cfg: Any) -> str:
    """Resolve normalized docking type (``"blind"`` or ``"pocket"``) from ``cfg``."""
    raw = _cfg_get(cfg, "type", "blind")
    normalized = _normalize_docking_type(None if raw is None else str(raw))
    return normalized or "blind"


def repo_id_slug(repo_id: str) -> str:
    """
    Convert a Hugging Face ``repo_id`` or revision into a safe single-segment directory name.

    :param repo_id: Hugging Face repository ID or revision string.
    :return: Sanitized single-segment directory slug.
    :raises ValueError: If ``repo_id`` yields an empty slug after sanitization.
    """
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "__", repo_id.strip())
    cleaned = re.sub(r"\.{2,}", "_", cleaned).strip("._-")
    if not cleaned:
        raise ValueError(f"Invalid Hugging Face repo ID: {repo_id!r}")
    return cleaned


def _require_nonempty_hf_value(
    raw: Any,
    *,
    label: str,
    cli_flag: str,
    env_var: str,
    when_provided: bool = False,
) -> str:
    """Validate and strip a Hugging Face repo ID or revision string."""
    cleaned = str(raw).strip()
    if not cleaned:
        suffix = " when provided" if when_provided else ""
        raise ValueError(
            f"Hugging Face {label} must be a non-empty string{suffix}. "
            f"Pass {cli_flag} or set {env_var}."
        )
    return cleaned


def _resolve_hf_repo_and_revision(cfg: Any) -> tuple[str, str]:
    """
    Resolve and validate Hugging Face ``(repo_id, revision)`` from ``cfg``, env vars, or defaults.

    :param cfg: Optional ``InferenceConfig`` or mapping providing ``hf_repo_id`` / ``hf_revision``.
    :return: Normalized ``(repo_id, revision)`` tuple.
    :raises ValueError: If an explicitly provided repo ID or revision is whitespace-only.
    """
    resolved: list[str] = []
    for key, env_var, default, label, cli_flag, when_provided in (
        ("hf_repo_id", HF_REPO_ENV_VAR, DEFAULT_HF_REPO_ID, "repo ID", "--hf_repo_id", False),
        ("hf_revision", HF_REVISION_ENV_VAR, DEFAULT_HF_REVISION, "revision", "--hf_revision", True),
    ):
        raw = _cfg_get(cfg, key)
        if raw is None or raw == "":
            raw = os.environ.get(env_var)
        resolved.append(
            default
            if (raw is None or raw == "")
            else _require_nonempty_hf_value(
                raw, label=label, cli_flag=cli_flag, env_var=env_var, when_provided=when_provided
            )
        )
    return resolved[0], resolved[1]


def _resolve_blind_hf_dir(
    download_dir: Path,
    repo_id: str,
    revision: str,
) -> Path:
    """
    Return the scoped local cache root for blind Hugging Face downloads.

    Layout rules (mirroring :meth:`ESM2Model.from_pretrained`):
      - Default repo + default revision -> ``<download_dir>``.
      - Default repo + non-default revision -> ``<download_dir>/rev__<rev_slug>``.
      - Custom repo + default revision -> ``<download_dir>/<repo_slug>``.
      - Custom repo + non-default revision -> ``<download_dir>/<repo_slug>/rev__<rev_slug>``.

    :param download_dir: Base download directory (default ``./models``).
    :param repo_id: Normalized Hugging Face repository ID.
    :param revision: Normalized Hugging Face revision.
    :return: Scoped local target directory :class:`Path`.
    """
    target = download_dir
    if repo_id != DEFAULT_HF_REPO_ID:
        target = target / repo_id_slug(repo_id)
    if revision != DEFAULT_HF_REVISION:
        target = target / f"rev__{repo_id_slug(revision)}"
    return target


def _resolve_pocket_hf_dirs(
    download_dir: Path,
    repo_id: str,
    revision: str,
) -> tuple[Path, Path, bool]:
    """
    Return ``(local_search_root, snapshot_local_dir, is_custom_repo)`` for pocket HF downloads.

    Layout rules:
      - Default repo + default revision -> search ``<download_dir>/pocket``, download
        ``pocket/**`` into ``<download_dir>``.
      - Default repo + non-default revision -> search ``<download_dir>/rev__<rev_slug>/pocket``,
        download ``pocket/**`` into ``<download_dir>/rev__<rev_slug>``.
      - Custom repo + default revision -> search and download into
        ``<download_dir>/pocket/<repo_slug>``.
      - Custom repo + non-default revision -> search and download into
        ``<download_dir>/pocket/<repo_slug>/rev__<rev_slug>``.

    :param download_dir: Base download directory (default ``./models``).
    :param repo_id: Normalized Hugging Face repository ID.
    :param revision: Normalized Hugging Face revision.
    :return: Tuple ``(local_search_root, snapshot_local_dir, is_custom_repo)``.
    """
    is_custom_repo = repo_id != DEFAULT_HF_REPO_ID
    if not is_custom_repo:
        snap_dir = _resolve_blind_hf_dir(download_dir, repo_id, revision)
        return snap_dir / "pocket", snap_dir, False

    custom_dir = _resolve_blind_hf_dir(download_dir / "pocket", repo_id, revision)
    return custom_dir, custom_dir, True


def _apply_docking_type_override(cfg: Any, override_type: str | None) -> Any:
    """
    Return a config copy/view with ``type`` set to ``override_type`` without mutating ``cfg``.

    :param cfg: Optional ``InferenceConfig``, mapping, or attribute-bearing config object.
    :param override_type: Normalized ``"blind"`` / ``"pocket"`` override, or ``None``.
    :return: Original ``cfg`` when ``override_type`` is ``None``, else a config copy/view
        whose docking type resolves to ``override_type``.
    """
    if override_type is None:
        return cfg
    if cfg is None:
        return InferenceConfig(
            type=override_type,
            model_dir=None,
            confidence_model_dir=None,
        )
    if isinstance(cfg, Mapping):
        return {**cfg, "type": override_type}
    if isinstance(cfg, InferenceConfig):
        return cfg if cfg.type == override_type else replace(cfg, type=override_type)
    return SimpleNamespace(
        type=override_type,
        score_model_dir=_cfg_get(cfg, "score_model_dir"),
        confidence_model_dir=_cfg_get(cfg, "confidence_model_dir"),
        model_dir=_cfg_get(cfg, "model_dir"),
        download_dir=_cfg_get(cfg, "download_dir"),
        hf_repo_id=_cfg_get(cfg, "hf_repo_id"),
        hf_revision=_cfg_get(cfg, "hf_revision"),
    )


def _find_pocket_confidence_dir(root: Path, *, allow_nested: bool = True) -> Path | None:
    """
    Return the first complete ``confidence_model/`` leaf directory under ``root``, or ``None``.

    :param root: Candidate pocket bundle or cache root directory.
    :param allow_nested: When ``True``, check ``<root>/pocket/confidence_model`` before
        ``<root>/confidence_model``.
    :return: Validated leaf ``Path`` if found, otherwise ``None``.
    """
    candidates = (
        (root / "pocket" / "confidence_model", root / "confidence_model")
        if allow_nested
        else (root / "confidence_model",)
    )
    for cand in candidates:
        if _is_model_leaf_dir(cand):
            return cand
    return None


def _resolve_pocket_bundle_dirs(
    root: Path,
    *,
    require_confidence: bool,
    allow_flat_root: bool = True,
    require_complete: bool = True,
) -> tuple[Path | None, Path | None]:
    """
    Locate ``(score_dir, confidence_dir)`` inside a pocket bundle or snapshot root.

    Checks ``<root>/pocket/score_model`` first, then (when ``allow_flat_root=True``)
    ``<root>/score_model`` and ``<root>`` itself as a direct leaf. Missing or incomplete
    ``confidence_model/`` directories return ``None`` cleanly.

    :param root: Candidate bundle or snapshot directory.
    :param require_confidence: Whether to also look for a companion ``confidence_model/``.
    :param allow_flat_root: When ``False`` (used for the shared default download root
        ``models/``), only inspect the ``pocket/`` subdirectory so blind
        ``models/score_model/`` is never mistaken for a pocket model.
    :param require_complete: When ``True`` (HF cache/snapshot lookup), require score
        candidates to be complete model leaf directories. When ``False`` (explicit
        ``--model_dir`` resolution), match existing ``pocket/score_model/`` or
        ``score_model/`` subdirectories via :meth:`Path.is_dir` so broken bundles fail fast
        on the exact missing file inside that subdirectory.
    :return: Pair ``(score_dir, conf_dir)`` where either element may be ``None``.
    """
    prefixes = (root / "pocket", root) if allow_flat_root else (root / "pocket",)
    for base in prefixes:
        cand_score = base / "score_model"
        if _is_model_leaf_dir(cand_score) if require_complete else cand_score.is_dir():
            cand_conf = base / "confidence_model"
            conf_dir = (
                cand_conf if (require_confidence and _is_model_leaf_dir(cand_conf)) else None
            )
            return cand_score, conf_dir

    if allow_flat_root and _is_model_leaf_dir(root):
        return root, None

    return None, None


def _download_hf_snapshot(
    repo_id: str,
    revision: str,
    *,
    local_dir: Path | None = None,
    docking_type: str = "blind",
) -> Path:
    """
    Download scoped model weight artifacts from Hugging Face Hub into ``local_dir``.

    Scoping rules:
      - ``docking_type == "blind"``: downloads only blind root artifacts
        (``score_model/*``, ``confidence_model/*``, ``*.yml``, ``*.yaml``, ``*.json``)
        with ``ignore_patterns=["pocket/**"]`` so pocket checkpoints are never fetched.
      - ``docking_type == "pocket"`` on :data:`DEFAULT_HF_REPO_ID`: downloads only
        ``pocket/**`` into ``local_dir`` (landing at ``<download_dir>/pocket/``).
      - ``docking_type == "pocket"`` on a custom ``repo_id``: downloads
        ``*.safetensors`` / YAML / JSON files into the isolated pocket target directory.

    :param repo_id: Hugging Face Hub repository identifier.
    :param revision: Branch, tag, or commit SHA to download.
    :param local_dir: Local destination directory (defaults to :data:`DEFAULT_DOWNLOAD_DIR`).
    :param docking_type: Normalized docking mode (``"blind"`` or ``"pocket"``).
    :return: Local snapshot root :class:`Path`.
    :raises ValueError: If ``repo_id`` is empty or ``docking_type`` is invalid.
    """
    repo_clean = _require_nonempty_hf_value(
        repo_id, label="repo ID", cli_flag="--hf_repo_id", env_var=HF_REPO_ENV_VAR
    )
    rev_clean = _require_nonempty_hf_value(
        revision,
        label="revision",
        cli_flag="--hf_revision",
        env_var=HF_REVISION_ENV_VAR,
        when_provided=True,
    )
    mode = _normalize_docking_type(docking_type or "blind")
    if mode is None:
        raise ValueError(
            f"Unsupported docking type {docking_type!r}; expected 'blind' or 'pocket'."
        )

    if mode == "pocket":
        eff_allow = (
            list(_HF_POCKET_ALLOW_PATTERNS)
            if repo_clean == DEFAULT_HF_REPO_ID
            else list(_HF_ALLOW_PATTERNS)
        )
        eff_ignore: list[str] | None = None
    else:
        eff_allow = list(_HF_BLIND_ALLOW_PATTERNS)
        eff_ignore = list(_HF_BLIND_IGNORE_PATTERNS)

    from huggingface_hub import snapshot_download

    target_dir = local_dir if local_dir is not None else DEFAULT_DOWNLOAD_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    dl_kwargs: dict[str, Any] = {
        "repo_id": repo_clean,
        "revision": rev_clean,
        "allow_patterns": eff_allow,
        "local_dir": str(target_dir),
        "local_files_only": is_offline_mode(),
    }
    if eff_ignore is not None:
        dl_kwargs["ignore_patterns"] = eff_ignore
    snapshot_path = snapshot_download(**dl_kwargs)
    return Path(snapshot_path)


def resolve_model_dirs(
    cfg: Any = None, *, require_confidence: bool = True
) -> tuple[Path, Path | None]:
    """
    Resolve ``(score_model_dir, confidence_model_dir)`` from local paths or HF Hub.

    Respects ``cfg.type`` (``"blind"`` default or ``"pocket"``):

    Resolution priority:
      1. Explicit ``score_model_dir`` / ``confidence_model_dir`` on ``cfg``.
      2. Explicit ``model_dir`` bundle directory (checking ``pocket/score_model/``
         first in pocket mode, then ``score_model/`` or direct leaf).
      3. ``download_dir`` (``cfg.download_dir`` / ``DIFFDOCK_MLX_DOWNLOAD_DIR``, defaulting to
         ``./models``), isolating custom ``hf_repo_id`` and non-default ``hf_revision``
         values into scoped subdirectories so default ``./models/`` never shadows or gets
         overwritten by them:
         - For ``type == "blind"``: uses ``<download_dir>`` for default
           :data:`DEFAULT_HF_REPO_ID` + :data:`DEFAULT_HF_REVISION`, isolating non-default
           repos under ``<download_dir>/<repo_slug>/`` and non-default revisions under
           ``.../rev__<rev_slug>/``. Reuses local ``{score_model,confidence_model}`` inside
           that scoped root with zero network calls, otherwise downloads blind-only
           artifacts from HF Hub (``ignore_patterns=["pocket/**"]``).
         - For ``type == "pocket"``: uses ``<download_dir>/pocket`` for default
           :data:`DEFAULT_HF_REPO_ID` + :data:`DEFAULT_HF_REVISION`,
           ``<download_dir>/rev__<rev_slug>/pocket`` for default repo at a non-default
           revision, and ``<download_dir>/pocket/<repo_slug>[/rev__<rev_slug>]`` for custom
           ``hf_repo_id`` repositories so blind ``models/score_model/`` and default pocket
           weights are never shadowed or clobbered. Downloads only ``pocket/**`` from
           :data:`DEFAULT_HF_REPO_ID` when absent. If ``confidence_model/`` is absent in
           pocket mode and no explicit ``confidence_model_dir`` was provided, returns
           ``(validated_score, None)`` cleanly.

    :param cfg: Optional ``InferenceConfig`` or mapping containing model path/HF overrides.
    :param require_confidence: When ``False``, skip confidence directory lookup and validation
        and return ``(score_dir, None)``.
    :return: Validated ``(score_model_dir, confidence_model_dir)`` tuple.
    :raises FileNotFoundError: If a resolved directory or required weight/config file is missing.
    :raises ValueError: If ``cfg.type`` is unsupported or the resolved HF repo ID / revision
        is empty or invalid.
    """
    docking_type = _get_docking_type(cfg)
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

    if bundle_dir is not None and not bundle_dir.exists():
        raise FileNotFoundError(
            f"Specified --model_dir does not exist: {bundle_dir}. "
            "Convert checkpoints first via `diffdock-mlx-convert` or omit --model_dir to "
            "use Hugging Face Hub."
        )

    if docking_type == "blind":
        if bundle_dir is not None:
            if score_dir is None:
                candidate_score = bundle_dir / "score_model"
                score_dir = (
                    bundle_dir
                    if (not candidate_score.is_dir() and _is_model_leaf_dir(bundle_dir))
                    else candidate_score
                )
            if require_confidence and conf_dir is None:
                candidate_conf = bundle_dir / "confidence_model"
                if candidate_conf.is_dir() or not _is_model_leaf_dir(bundle_dir):
                    conf_dir = candidate_conf

        if score_dir is None or (require_confidence and conf_dir is None):
            repo_id, revision = _resolve_hf_repo_and_revision(cfg)
            blind_local_root = _resolve_blind_hf_dir(target_download_dir, repo_id, revision)
            if score_dir is None and _is_model_leaf_dir(blind_local_root / "score_model"):
                score_dir = blind_local_root / "score_model"
            if (
                require_confidence
                and conf_dir is None
                and _is_model_leaf_dir(blind_local_root / "confidence_model")
            ):
                conf_dir = blind_local_root / "confidence_model"

            if score_dir is None or (require_confidence and conf_dir is None):
                snap_root = _download_hf_snapshot(
                    repo_id,
                    revision,
                    local_dir=blind_local_root,
                    docking_type="blind",
                )
                if score_dir is None:
                    score_dir = snap_root / "score_model"
                if require_confidence and conf_dir is None:
                    conf_dir = snap_root / "confidence_model"
    else:
        # Pocket mode: confidence_model/ is optional unless explicitly requested
        need_conf = require_confidence and conf_dir is None
        if bundle_dir is not None:
            if score_dir is None:
                bundle_score, bundle_conf = _resolve_pocket_bundle_dirs(
                    bundle_dir,
                    require_confidence=need_conf,
                    allow_flat_root=True,
                    require_complete=False,
                )
                score_dir = (
                    bundle_score if bundle_score is not None else (bundle_dir / "score_model")
                )
                if need_conf:
                    conf_dir = bundle_conf
            elif need_conf:
                conf_dir = _find_pocket_confidence_dir(bundle_dir, allow_nested=True)

        if score_dir is None or (need_conf and bundle_dir is None):
            repo_id, revision = _resolve_hf_repo_and_revision(cfg)
            pocket_local_root, snap_local_dir, is_custom_repo = _resolve_pocket_hf_dirs(
                target_download_dir, repo_id, revision
            )
            if score_dir is None:
                local_score, local_conf = _resolve_pocket_bundle_dirs(
                    pocket_local_root,
                    require_confidence=need_conf,
                    allow_flat_root=True,
                )
                if local_score is not None:
                    score_dir = local_score
                    if need_conf:
                        conf_dir = local_conf
                else:
                    snap_root = _download_hf_snapshot(
                        repo_id,
                        revision,
                        local_dir=snap_local_dir,
                        docking_type="pocket",
                    )
                    snap_score, snap_conf = _resolve_pocket_bundle_dirs(
                        snap_root,
                        require_confidence=need_conf,
                        allow_flat_root=(is_custom_repo or snap_root.name == "pocket"),
                    )
                    fallback_score = (
                        (snap_root / "score_model")
                        if is_custom_repo
                        else (snap_root / "pocket" / "score_model")
                    )
                    score_dir = snap_score if snap_score is not None else fallback_score
                    if need_conf:
                        conf_dir = snap_conf
            else:
                # Explicit score_model_dir without confidence_model_dir: reuse local pocket
                # confidence only if already populated; never trigger network download.
                conf_dir = _find_pocket_confidence_dir(
                    pocket_local_root, allow_nested=is_custom_repo
                )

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


def _instantiate_model(
    model_cls: Any,
    params: ModelConfig,
    *,
    use_custom_kernel: bool = True,
) -> Any:
    """Instantiate ``model_cls`` from ``params``, forwarding ``use_custom_kernel`` when supported."""
    if hasattr(model_cls, "from_config"):
        sig = inspect.signature(model_cls.from_config)
        accepts_kernel = "use_custom_kernel" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if accepts_kernel:
            return model_cls.from_config(params, use_custom_kernel=use_custom_kernel)
        return model_cls.from_config(params)
    return model_cls(params)


def load_single_model(
    model_dir: str | Path,
    model_cls: Any,
    *,
    strict: bool = True,
    weights_filename: str = "model.safetensors",
    use_custom_kernel: bool = True,
    params: ModelConfig | Mapping[str, Any] | None = None,
) -> tuple[Any, ModelConfig]:
    """
    Instantiate ``model_cls`` from ``model_parameters.yml`` (or ``params``), load safetensors, and set ``eval()``.

    :param model_dir: Directory containing ``model_parameters.yml`` and weights file.
    :param model_cls: Model class exposing ``from_config(params)`` (or accepting ``params``).
    :param strict: Whether to enforce exact weight-key matching in ``load_weights``.
    :param weights_filename: Safetensors filename inside ``model_dir``.
    :param use_custom_kernel: Enable custom Metal tensor-product kernels in ``e3nn-mlx``.
    :param params: Optional pre-parsed :class:`ModelConfig` or parameter mapping. When provided,
        skips re-reading ``model_parameters.yml`` from disk.
    :return: Tuple ``(model, model_config)`` with ``model`` in ``eval()`` mode.
    :raises FileNotFoundError: If ``weights_filename`` (or ``model_parameters.yml`` when
        ``params`` is ``None``) does not exist in ``model_dir``.
    :raises TypeError: If ``params`` has an invalid type or loaded weights are not a tensor dictionary.
    """
    resolved_dir = Path(model_dir).expanduser()
    if params is None:
        resolved_params = load_model_parameters(resolved_dir)
    elif isinstance(params, ModelConfig):
        resolved_params = params
    elif isinstance(params, Mapping):
        resolved_params = ModelConfig.from_dict(params)
    else:
        raise TypeError(
            f"params must be a ModelConfig, Mapping, or None, got {params.__class__.__name__}"
        )
    st_path = resolved_dir / weights_filename
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing safetensors weights file: {st_path}")

    model = _instantiate_model(model_cls, resolved_params, use_custom_kernel=use_custom_kernel)

    import mlx.core as mx

    loaded = mx.load(str(st_path))
    if not isinstance(loaded, dict):
        raise TypeError(
            f"Expected tensor dictionary in {st_path}, got {loaded.__class__.__name__}"
        )
    model.load_weights(list(loaded.items()), strict=strict)
    model.eval()
    return model, resolved_params


def _validate_score_docking_type(
    score_params: ModelConfig,
    score_dir: Path,
    docking_type: str,
) -> None:
    """Guard against blind/pocket configuration mismatches on the loaded score model."""
    mode = _normalize_docking_type(docking_type)
    if mode is None:
        raise ValueError(
            f"Unsupported docking type {docking_type!r}; expected 'blind' or 'pocket'."
        )
    if mode == "pocket":
        if not score_params.all_atoms:
            raise ValueError(
                f"Docking type 'pocket' requires an all-atom pocket score model "
                f"(all_atoms=True), but {score_dir} has all_atoms=False (blind CGModel). "
                "Pass --type blind or point to a pocket score model."
            )
    else:
        if score_params.all_atoms or score_params.pocket_reduction:
            raise ValueError(
                f"Docking type 'blind' requires a coarse-grained blind score model "
                f"(all_atoms=False, pocket_reduction=False), but {score_dir} has "
                f"all_atoms={score_params.all_atoms}, "
                f"pocket_reduction={score_params.pocket_reduction}. "
                "Pass --type pocket or point to a blind score model."
            )


def load_score_and_confidence_models(
    cfg_or_score_dir: Any = None,
    conf_dir: str | Path | None = None,
    *,
    cfg: Any = None,
    score_dir: str | Path | None = None,
    load_confidence: bool = True,
    strict: bool = True,
    use_custom_kernel: bool = True,
    docking_type: str | None = None,
) -> tuple[Any, ModelConfig, Any | None, ModelConfig | None]:
    """
    Load DiffDock-MLX score and optional confidence models in ``eval()`` mode.

    Supports both calling conventions:
      - Config-driven: ``load_score_and_confidence_models(cfg=eff_cfg, load_confidence=True)``
        (or positional ``load_score_and_confidence_models(eff_cfg, ...)`` / ``()``),
        which calls :func:`resolve_model_dirs`, guards against blind/pocket score
        mismatches, and returns ``conf_model=None, conf_cfg=None`` cleanly when
        confidence scoring is skipped or absent in pocket mode.
      - Explicit paths (backward compatible):
        ``load_score_and_confidence_models(score_dir, conf_dir=None, strict=True)`` for
        direct leaf directories, or a bundle directory path containing ``score_model/``
        and/or ``pocket/score_model/`` (resolved via :func:`resolve_model_dirs` so
        pocket bundles resolve pocket-first with optional confidence and blind bundles
        fail fast when ``load_confidence=True`` and ``confidence_model/`` is missing).

    Automatically dispatches :class:`DiffDockAllAtomScoreModel` when
    ``score_cfg.all_atoms`` is ``True``, otherwise :class:`DiffDockScoreModel`.

    :param cfg_or_score_dir: ``InferenceConfig``/mapping (config-driven mode), explicit
        score directory (or bundle directory) path, or ``None``.
    :param conf_dir: Optional explicit confidence model directory when passing ``score_dir``.
    :param cfg: Optional keyword ``InferenceConfig``/mapping (may also supply ``type``
        for bundle resolution and validation alongside explicit ``score_dir``).
    :param score_dir: Optional keyword explicit score model directory path.
    :param load_confidence: When ``False``, skip loading the confidence model and return
        ``(score_model, score_cfg, None, None)``.
    :param strict: Whether to enforce exact weight-key matching in ``load_weights``.
    :param use_custom_kernel: Enable custom Metal tensor-product kernels in ``e3nn-mlx``.
    :param docking_type: Optional explicit ``"blind"`` / ``"pocket"`` resolution and
        validation override (``None`` or blank strings are treated as unset).
    :return: Tuple ``(score_model, score_cfg, conf_model, conf_cfg)`` where confidence
        entries are ``None`` when confidence loading is skipped or unavailable.
    :raises FileNotFoundError: If a required weight or parameter file is missing.
    :raises TypeError: If conflicting positional and keyword arguments are supplied.
    :raises ValueError: If ``docking_type`` is invalid or the resolved score checkpoint
        mismatches the requested docking type.
    """
    is_first_path = isinstance(cfg_or_score_dir, (str, Path, os.PathLike))
    if is_first_path:
        if score_dir is not None:
            raise TypeError("Provide either positional score_dir or keyword score_dir, not both.")
        explicit_score_path: Path | None = Path(os.fspath(cfg_or_score_dir)).expanduser()
        eff_cfg = cfg
    else:
        if cfg_or_score_dir is not None and cfg is not None:
            raise TypeError("Provide either positional cfg or keyword cfg, not both.")
        eff_cfg = cfg_or_score_dir if cfg_or_score_dir is not None else cfg
        explicit_score_path = Path(score_dir).expanduser() if score_dir is not None else None

    if explicit_score_path is None and conf_dir is not None:
        raise TypeError("conf_dir requires score_dir when not resolving paths from cfg.")

    override_type = _normalize_docking_type(docking_type)
    preloaded_score_params: tuple[Path, ModelConfig] | None = None

    if explicit_score_path is not None:
        expected_type: str | None = (
            override_type
            if override_type is not None
            else (_get_docking_type(eff_cfg) if eff_cfg is not None else None)
        )
        if conf_dir is not None or _is_model_leaf_dir(explicit_score_path):
            resolved_score_dir = explicit_score_path
            resolved_conf_dir: Path | None = (
                Path(conf_dir).expanduser() if (load_confidence and conf_dir is not None) else None
            )
        else:
            bundle_arg = (
                str(explicit_score_path.resolve())
                if str(explicit_score_path) in _UPSTREAM_LEGACY_SCORE_DIRS
                else str(explicit_score_path)
            )
            if expected_type in ("pocket", "blind"):
                resolved_score_dir, resolved_conf_dir = resolve_model_dirs(
                    {"type": expected_type, "model_dir": bundle_arg},
                    require_confidence=load_confidence,
                )
            elif not explicit_score_path.exists():
                raise FileNotFoundError(f"Model directory does not exist: {explicit_score_path}")
            elif (explicit_score_path / "score_model").is_dir():
                flat_score_dir = explicit_score_path / "score_model"
                flat_params = load_model_parameters(flat_score_dir)
                preloaded_score_params = (flat_score_dir, flat_params)
                inferred_type = "pocket" if flat_params.all_atoms else "blind"
                resolved_score_dir, resolved_conf_dir = resolve_model_dirs(
                    {"type": inferred_type, "model_dir": bundle_arg},
                    require_confidence=load_confidence,
                )
            elif (explicit_score_path / "pocket" / "score_model").is_dir():
                resolved_score_dir, resolved_conf_dir = resolve_model_dirs(
                    {"type": "pocket", "model_dir": bundle_arg},
                    require_confidence=load_confidence,
                )
            else:
                resolved_score_dir = explicit_score_path
                resolved_conf_dir = None
    else:
        expected_type = override_type if override_type is not None else _get_docking_type(eff_cfg)
        resolve_cfg = _apply_docking_type_override(eff_cfg, override_type)
        resolved_score_dir, resolved_conf_dir = resolve_model_dirs(
            resolve_cfg, require_confidence=load_confidence
        )

    if (
        preloaded_score_params is not None
        and preloaded_score_params[0].resolve() == resolved_score_dir.resolve()
    ):
        score_params = preloaded_score_params[1]
    else:
        score_params = load_model_parameters(resolved_score_dir)
    if expected_type is not None:
        _validate_score_docking_type(score_params, resolved_score_dir, expected_type)

    if score_params.all_atoms:
        from diffdock_mlx.nn.pocket_score_model import DiffDockAllAtomScoreModel

        score_cls: Any = DiffDockAllAtomScoreModel
    else:
        from diffdock_mlx.nn.score_model import DiffDockScoreModel

        score_cls = DiffDockScoreModel

    score_model, score_params = load_single_model(
        resolved_score_dir,
        score_cls,
        strict=strict,
        use_custom_kernel=use_custom_kernel,
        params=score_params,
    )
    if resolved_conf_dir is None or not load_confidence:
        return score_model, score_params, None, None

    from diffdock_mlx.nn.confidence_model import DiffDockConfidenceModel

    conf_model, conf_params = load_single_model(
        resolved_conf_dir,
        DiffDockConfidenceModel,
        strict=strict,
        use_custom_kernel=use_custom_kernel,
    )
    return score_model, score_params, conf_model, conf_params


__all__ = [
    "DEFAULT_DOWNLOAD_DIR",
    "DEFAULT_HF_REPO_ID",
    "DEFAULT_HF_REVISION",
    "DOWNLOAD_DIR_ENV_VAR",
    "HF_REPO_ENV_VAR",
    "HF_REVISION_ENV_VAR",
    "is_esm2_model_dir",
    "is_offline_mode",
    "load_model_parameters",
    "load_score_and_confidence_models",
    "load_single_model",
    "repo_id_slug",
    "resolve_download_dir",
    "resolve_esm2_model_dir",
    "resolve_model_dirs",
]
