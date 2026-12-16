"""Native pure-MLX implementation of Meta ESM-2 (``facebook/esm2_t33_650M_UR50D``).

Zero PyTorch and zero ``fair-esm`` dependencies. Weights (``model.safetensors``),
vocabulary (``vocab.txt``), and config (``config.json``) are fetched directly from
Hugging Face via ``huggingface_hub.hf_hub_download`` and loaded via ``mx.load``.

Key numerical parity details vs. ``fair-esm`` ``esm2_t33_650M_UR50D``:
- Pre-LN 33-layer Transformer encoder (``hidden_size=1280``, ``intermediate_size=5120``,
  ``20`` heads, ``head_dim=64``, ``layer_norm_eps=1e-5``).
- Exact ``mlx.nn.gelu`` (erf-based, NOT tanh approximation).
- Fused Metal GPT-NeoX half-split RoPE (``mx.fast.rope(..., traditional=False)``) and
  fused Metal scaled dot-product attention (``mx.fast.scaled_dot_product_attention``).
- ``token_dropout=True`` applies the exact ``(1 - 0.12) / (1 - mask_ratio_observed)``
  embedding scale (``0.88`` when no ``<mask>`` tokens are present) BEFORE Layer 0 even
  during inference, then zeroes ``<pad>`` embeddings and masks pad keys with ``-inf``.
- Because rotary embeddings require no fixed position table, long chains up to 4096+
  residues run cleanly without upstream's 1022-residue truncation crash.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
from huggingface_hub import hf_hub_download
from mlx import nn

DEFAULT_ESM2_MODEL_ID = "facebook/esm2_t33_650M_UR50D"

DEFAULT_ESM2_VOCAB: tuple[str, ...] = (
    "<cls>",
    "<pad>",
    "<eos>",
    "<unk>",
    "L",
    "A",
    "G",
    "V",
    "S",
    "E",
    "R",
    "T",
    "I",
    "D",
    "P",
    "K",
    "Q",
    "N",
    "F",
    "Y",
    "M",
    "H",
    "W",
    "C",
    "X",
    "B",
    "U",
    "Z",
    "O",
    ".",
    "-",
    "<null_1>",
    "<mask>",
)

_IGNORED_HF_PREFIXES: tuple[str, ...] = (
    "lm_head.",
    "esm.contact_head.",
    "esm.embeddings.position_embeddings.",
    "esm.pooler.",
)

_IGNORED_HF_SUFFIXES: tuple[str, ...] = (".position_ids",)


@dataclass(frozen=True)
class ESM2Config:
    """Configuration for native MLX ESM-2 encoder."""

    vocab_size: int = 33
    hidden_size: int = 1280
    num_hidden_layers: int = 33
    num_attention_heads: int = 20
    intermediate_size: int = 5120
    layer_norm_eps: float = 1e-5
    pad_token_id: int = 1
    mask_token_id: int = 32
    token_dropout: bool = True
    rope_base: float = 10000.0

    @property
    def head_dim(self) -> int:
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_json(cls, path: Path | str) -> ESM2Config:
        """
        Load configuration from a Hugging Face ESM-2 ``config.json``.

        :param path: Path to the ESM-2 ``config.json`` file.
        :return: Parsed ``ESM2Config`` instance.
        :raises ValueError: If the checkpoint uses unsupported position embeddings, activation,
            or pre-embedding LayerNorm settings.
        """
        with Path(path).open("r", encoding="utf-8") as fh:
            raw = json.load(fh)

        pos_type = raw.get("position_embedding_type", "rotary")
        if pos_type != "rotary":
            raise ValueError(
                f"Only rotary-embedding ESM-2 checkpoints are supported, got {pos_type!r}"
            )
        hidden_act = raw.get("hidden_act", "gelu")
        if hidden_act != "gelu":
            raise ValueError(f"Expected hidden_act='gelu', got {hidden_act!r}")
        if raw.get("emb_layer_norm_before", False):
            raise ValueError("emb_layer_norm_before=True is not supported for ESM-2")

        return cls(
            vocab_size=int(raw.get("vocab_size", 33)),
            hidden_size=int(raw.get("hidden_size", 1280)),
            num_hidden_layers=int(raw.get("num_hidden_layers", 33)),
            num_attention_heads=int(raw.get("num_attention_heads", 20)),
            intermediate_size=int(raw.get("intermediate_size", 5120)),
            layer_norm_eps=float(raw.get("layer_norm_eps", 1e-5)),
            pad_token_id=int(raw.get("pad_token_id", 1)),
            mask_token_id=int(raw.get("mask_token_id", 32)),
            token_dropout=bool(raw.get("token_dropout", True)),
            rope_base=float(raw.get("rope_base", 10000.0)),
        )


class ESM2Tokenizer:
    """Tokenizer matching Hugging Face ``vocab.txt`` and ``fair-esm`` ESM-1b/ESM-2 alphabet."""

    def __init__(self, vocab: Sequence[str] = DEFAULT_ESM2_VOCAB) -> None:
        self.vocab: tuple[str, ...] = tuple(vocab)
        self.tok_to_idx: dict[str, int] = {tok: i for i, tok in enumerate(self.vocab)}
        self.cls_idx: int = self.tok_to_idx["<cls>"]
        self.pad_idx: int = self.tok_to_idx["<pad>"]
        self.eos_idx: int = self.tok_to_idx["<eos>"]
        self.unk_idx: int = self.tok_to_idx["<unk>"]
        self.mask_idx: int = self.tok_to_idx["<mask>"]
        self._special_tokens: tuple[str, ...] = tuple(
            tok for tok in self.vocab if len(tok) > 1
        )

    @classmethod
    def from_vocab_file(cls, path: Path | str) -> ESM2Tokenizer:
        """
        Load vocabulary tokens line-by-line from ``vocab.txt``.

        :param path: Path to the Hugging Face ``vocab.txt`` file.
        :return: Initialized ``ESM2Tokenizer``.
        """
        tokens = [
            line.strip()
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return cls(tokens)

    def __len__(self) -> int:
        return len(self.vocab)

    def tokenize(self, sequence: str) -> list[str]:
        """
        Split a protein sequence into vocabulary tokens, preserving multi-character special tokens.

        :param sequence: Amino acid sequence string.
        :return: List of token strings.
        """
        if not sequence:
            return []
        if "<" not in sequence:
            return list(sequence)

        pieces: list[str] = [sequence]
        for special in self._special_tokens:
            next_pieces: list[str] = []
            for piece in pieces:
                if piece in self._special_tokens:
                    next_pieces.append(piece)
                    continue
                parts = piece.split(special)
                for idx, part in enumerate(parts):
                    if part:
                        next_pieces.append(part)
                    if idx < len(parts) - 1:
                        next_pieces.append(special)
            pieces = next_pieces

        tokens: list[str] = []
        for piece in pieces:
            if piece in self._special_tokens:
                tokens.append(piece)
            else:
                tokens.extend(piece)
        return tokens

    def encode(self, sequence: str, *, add_special_tokens: bool = True) -> list[int]:
        """
        Encode a chain string into token IDs, mapping unknown residues to ``<unk>``.

        :param sequence: Amino acid sequence string.
        :param add_special_tokens: If ``True``, wrap token IDs with ``<cls>`` and ``<eos>``.
        :return: List of integer token IDs.
        """
        ids = [self.tok_to_idx.get(tok, self.unk_idx) for tok in self.tokenize(sequence)]
        if add_special_tokens:
            return [self.cls_idx, *ids, self.eos_idx]
        return ids

    def batch_encode(self, sequences: Sequence[str]) -> tuple[mx.array, list[int]]:
        """
        Encode and right-pad a batch of chains into an int32 ``(B, T)`` MLX array.

        :param sequences: Non-empty sequence of protein chain amino acid strings.
        :return: Tuple ``(tokens, residue_lengths)`` where each row is
            ``[<cls>, ...residues..., <eos>, <pad>, ...]``.
        :raises ValueError: If ``sequences`` is empty.
        """
        if not sequences:
            raise ValueError("sequences must be non-empty")
        encoded = [self.encode(seq, add_special_tokens=True) for seq in sequences]
        residue_lengths = [len(ids) - 2 for ids in encoded]
        max_len = max(len(ids) for ids in encoded)
        batch = np.full((len(encoded), max_len), self.pad_idx, dtype=np.int32)
        for i, ids in enumerate(encoded):
            batch[i, : len(ids)] = ids
        return mx.array(batch, dtype=mx.int32), residue_lengths


class ESM2SelfAttention(nn.Module):
    """Multi-head self-attention with fused Metal RoPE and SDPA."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})"
            )
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.rope_base = float(rope_base)

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=True)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=True)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=True)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=True)

        # Stored as frequencies (1 / inv_freq) for mx.fast.rope(..., base=None, freqs=...).
        # Loaded from checkpoint rotary_embeddings.inv_freq to match Meta's exact FP16-rounded
        # inv_freq buffer in facebook/esm2_t33_650M_UR50D.
        default_freqs = self.rope_base ** (
            np.arange(0, self.head_dim, 2, dtype=np.float64) / self.head_dim
        )
        self.rope_freqs = mx.array(default_freqs.astype(np.float32), dtype=mx.float32)
        self.freeze(keys=["rope_freqs"], recurse=False)

    def __call__(self, x: mx.array, attn_mask: mx.array | None = None) -> mx.array:
        b, t, d = x.shape
        q = self.q_proj(x).reshape(b, t, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, t, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, t, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = mx.fast.rope(
            q,
            dims=self.head_dim,
            traditional=False,
            base=None,
            scale=1.0,
            offset=0,
            freqs=self.rope_freqs,
        )
        k = mx.fast.rope(
            k,
            dims=self.head_dim,
            traditional=False,
            base=None,
            scale=1.0,
            offset=0,
            freqs=self.rope_freqs,
        )

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=attn_mask)
        out = out.transpose(0, 2, 1, 3).reshape(b, t, d)
        return self.out_proj(out)


class ESM2EncoderLayer(nn.Module):
    """Single Pre-LN ESM-2 Transformer encoder block."""

    def __init__(self, config: ESM2Config) -> None:
        super().__init__()
        self.attention_layer_norm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.self_attn = ESM2SelfAttention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            rope_base=config.rope_base,
        )
        self.final_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=True)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=True)

    def __call__(self, x: mx.array, attn_mask: mx.array | None = None) -> mx.array:
        residual = x
        h = self.attention_layer_norm(x)
        x = residual + self.self_attn(h, attn_mask=attn_mask)

        residual = x
        h = self.final_layer_norm(x)
        h = self.fc2(nn.gelu(self.fc1(h)))
        return residual + h


def map_hf_esm2_weights(
    raw_weights: dict[str, mx.array],
    num_layers: int = 33,
) -> list[tuple[str, mx.array]]:
    """
    Map Hugging Face ``facebook/esm2_*`` safetensors keys to ``ESM2Model`` keys.

    Ignores unused LM head, contact head, pooler, learned position embeddings, and
    position ID buffers, and converts ``rotary_embeddings.inv_freq`` to ``rope_freqs``.

    :param raw_weights: Mapping of Hugging Face tensor names to MLX arrays.
    :param num_layers: Number of Transformer encoder layers expected in the checkpoint.
    :return: List of ``(mlx_key, float32_array)`` pairs ready for ``load_weights``.
    :raises ValueError: If unexpected or missing required tensor keys are encountered.
    """
    key_map: dict[str, str] = {
        "esm.embeddings.word_embeddings.weight": "word_embeddings.weight",
        "esm.encoder.emb_layer_norm_after.weight": "emb_layer_norm_after.weight",
        "esm.encoder.emb_layer_norm_after.bias": "emb_layer_norm_after.bias",
    }
    inv_freq_map: dict[str, str] = {}
    for i in range(num_layers):
        hf_prefix = f"esm.encoder.layer.{i}"
        mlx_prefix = f"layers.{i}"
        inv_freq_map[f"{hf_prefix}.attention.self.rotary_embeddings.inv_freq"] = (
            f"{mlx_prefix}.self_attn.rope_freqs"
        )
        for suffix in ("weight", "bias"):
            key_map[f"{hf_prefix}.attention.LayerNorm.{suffix}"] = (
                f"{mlx_prefix}.attention_layer_norm.{suffix}"
            )
            key_map[f"{hf_prefix}.attention.self.query.{suffix}"] = (
                f"{mlx_prefix}.self_attn.q_proj.{suffix}"
            )
            key_map[f"{hf_prefix}.attention.self.key.{suffix}"] = (
                f"{mlx_prefix}.self_attn.k_proj.{suffix}"
            )
            key_map[f"{hf_prefix}.attention.self.value.{suffix}"] = (
                f"{mlx_prefix}.self_attn.v_proj.{suffix}"
            )
            key_map[f"{hf_prefix}.attention.output.dense.{suffix}"] = (
                f"{mlx_prefix}.self_attn.out_proj.{suffix}"
            )
            key_map[f"{hf_prefix}.LayerNorm.{suffix}"] = (
                f"{mlx_prefix}.final_layer_norm.{suffix}"
            )
            key_map[f"{hf_prefix}.intermediate.dense.{suffix}"] = f"{mlx_prefix}.fc1.{suffix}"
            key_map[f"{hf_prefix}.output.dense.{suffix}"] = f"{mlx_prefix}.fc2.{suffix}"

    mapped: list[tuple[str, mx.array]] = []
    seen_hf_keys: set[str] = set()
    unexpected_keys: list[str] = []

    for hf_key, tensor in raw_weights.items():
        if hf_key in key_map:
            arr = tensor if tensor.dtype == mx.float32 else tensor.astype(mx.float32)
            mapped.append((key_map[hf_key], arr))
            seen_hf_keys.add(hf_key)
        elif hf_key in inv_freq_map:
            inv_freq_f32 = tensor if tensor.dtype == mx.float32 else tensor.astype(mx.float32)
            inv_freq_np = np.asarray(inv_freq_f32, dtype=np.float64)
            freqs_arr = mx.array((1.0 / inv_freq_np).astype(np.float32), dtype=mx.float32)
            mapped.append((inv_freq_map[hf_key], freqs_arr))
            seen_hf_keys.add(hf_key)
        elif hf_key.startswith(_IGNORED_HF_PREFIXES) or hf_key.endswith(_IGNORED_HF_SUFFIXES):
            continue
        else:
            unexpected_keys.append(hf_key)

    if unexpected_keys:
        raise ValueError(
            f"Unexpected tensor keys in ESM-2 checkpoint: {sorted(unexpected_keys)[:10]}"
        )

    missing_keys = (set(key_map.keys()) | set(inv_freq_map.keys())) - seen_hf_keys
    if missing_keys:
        raise ValueError(
            f"Missing required ESM-2 tensor keys: {sorted(missing_keys)[:10]}"
        )

    return mapped


class ESM2Model(nn.Module):
    """Native pure-MLX ESM-2 encoder outputting final LayerNorm representations."""

    def __init__(
        self,
        config: ESM2Config | None = None,
        tokenizer: ESM2Tokenizer | None = None,
    ) -> None:
        super().__init__()
        cfg = config if config is not None else ESM2Config()
        tok = tokenizer if tokenizer is not None else ESM2Tokenizer()
        # Keep non-parameter metadata outside nn.Module's parameter state tree.
        object.__setattr__(self, "_config", cfg)
        object.__setattr__(self, "_tokenizer", tok)

        self.word_embeddings = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = [ESM2EncoderLayer(cfg) for _ in range(cfg.num_hidden_layers)]
        self.emb_layer_norm_after = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)

    @property
    def config(self) -> ESM2Config:
        return self._config

    @property
    def tokenizer(self) -> ESM2Tokenizer:
        return self._tokenizer

    def __call__(
        self,
        tokens: mx.array,
        *,
        has_padding: bool | None = None,
    ) -> mx.array:
        """
        Run the ESM-2 Transformer encoder stack (``config.num_hidden_layers`` layers)
        and final LayerNorm.

        :param tokens: Int32 token IDs of shape ``(B, T)`` with ``<cls>`` / ``<eos>``
            framing and optional ``<pad>`` (``config.pad_token_id``, default ``1``) right-padding.
        :param has_padding: Optional hint indicating whether ``tokens`` contains any
            ``<pad>`` tokens. When ``False``, skips zeroing ``<pad>`` embeddings and
            constructing an additive SDPA attention mask.
        :return: Float32 hidden states after ``emb_layer_norm_after`` with shape
            ``(B, T, hidden_size)``.
        :raises ValueError: If ``tokens`` is not a 2D ``(B, T)`` array.
        """
        if tokens.ndim != 2:
            raise ValueError(f"Expected 2D tokens array (B, T), got shape {tokens.shape}")

        cfg = self._config
        padding_mask = tokens == cfg.pad_token_id
        x = self.word_embeddings(tokens)

        if cfg.token_dropout:
            mask_positions = tokens == cfg.mask_token_id
            x = mx.where(mask_positions[..., None], mx.array(0.0, dtype=x.dtype), x)
            mask_ratio_train = 0.15 * 0.8  # 0.12 -> scale 0.88 when unmasked
            src_lengths = mx.maximum((~padding_mask).sum(axis=-1), 1).astype(x.dtype)
            mask_ratio_observed = mask_positions.sum(axis=-1).astype(x.dtype) / src_lengths
            denom = 1.0 - mask_ratio_observed
            safe_denom = mx.where(denom > 0.0, denom, mx.array(1.0, dtype=x.dtype))
            scale = mx.where(
                denom > 0.0,
                (1.0 - mask_ratio_train) / safe_denom,
                mx.array(0.0, dtype=x.dtype),
            )
            x = x * scale[:, None, None]

        if has_padding is None:
            has_padding = bool(mx.any(padding_mask).item())

        if has_padding:
            x = mx.where(padding_mask[..., None], mx.array(0.0, dtype=x.dtype), x)
            # Avoid all-(-inf) SDPA softmax rows (which produce NaN) when a row is 100% <pad>.
            all_padded = mx.all(padding_mask, axis=-1)
            effective_key_pad = padding_mask & (~all_padded[:, None])
            attn_mask: mx.array | None = mx.where(
                effective_key_pad[:, None, None, :],
                mx.array(-float("inf"), dtype=x.dtype),
                mx.array(0.0, dtype=x.dtype),
            )
        else:
            attn_mask = None

        for layer in self.layers:
            x = layer(x, attn_mask=attn_mask)

        return self.emb_layer_norm_after(x)

    def embed_sequence(
        self,
        sequence: str,
        tokenizer: ESM2Tokenizer | None = None,
    ) -> mx.array:
        """
        Compute final-layer per-residue embeddings ``(L, hidden_size)`` for one chain
        (layer 33 for ``esm2_t33_650M_UR50D``).

        :param sequence: Amino acid sequence for a single protein chain.
        :param tokenizer: Optional tokenizer override (defaults to ``self.tokenizer``).
        :return: Float32 MLX array of shape ``(L, hidden_size)``.
        """
        tok = tokenizer if tokenizer is not None else self._tokenizer
        if not sequence:
            return mx.zeros((0, self._config.hidden_size), dtype=mx.float32)

        token_ids = tok.encode(sequence, add_special_tokens=True)
        residue_len = len(token_ids) - 2
        tokens = mx.array([token_ids], dtype=mx.int32)
        has_padding = bool(mx.any(tokens == self._config.pad_token_id).item())
        hidden = self(tokens, has_padding=has_padding)
        return hidden[0, 1 : residue_len + 1]

    def embed_chains(
        self,
        sequences: Sequence[str],
        tokenizer: ESM2Tokenizer | None = None,
        max_tokens_per_batch: int = 4096,
    ) -> list[np.ndarray]:
        """
        Compute per-residue float32 embeddings for multiple chains in input order.

        Chains are length-sorted into token-budgeted batches to minimize padding while
        never truncating long chains (chains exceeding ``max_tokens_per_batch`` run
        individually with ``B = 1``).

        :param sequences: Protein chain amino acid sequences.
        :param tokenizer: Optional tokenizer override (defaults to ``self.tokenizer``).
        :param max_tokens_per_batch: Maximum padded tokens per batched forward pass.
        :return: List of contiguous ``(L_i, hidden_size)`` float32 NumPy arrays in input order.
        """
        tok = tokenizer if tokenizer is not None else self._tokenizer
        hidden_size = self._config.hidden_size
        results: list[np.ndarray | None] = [None] * len(sequences)

        non_empty: list[tuple[int, int, str]] = []
        for idx, seq in enumerate(sequences):
            if not seq:
                results[idx] = np.zeros((0, hidden_size), dtype=np.float32)
            else:
                # +2 accounts for <cls> and <eos> tokens
                non_empty.append((len(tok.tokenize(seq)) + 2, idx, seq))

        if not non_empty:
            return [arr for arr in results if arr is not None]

        non_empty.sort(key=lambda item: item[0])

        batches: list[list[tuple[int, str]]] = []
        current_batch: list[tuple[int, str]] = []
        current_max_len = 0
        for tok_len, idx, seq in non_empty:
            candidate_max = max(current_max_len, tok_len)
            if current_batch and candidate_max * (len(current_batch) + 1) > max_tokens_per_batch:
                batches.append(current_batch)
                current_batch = []
                current_max_len = 0
            current_batch.append((idx, seq))
            current_max_len = max(current_max_len, tok_len)
        if current_batch:
            batches.append(current_batch)

        for batch in batches:
            batch_indices = [idx for idx, _ in batch]
            batch_seqs = [seq for _, seq in batch]
            tokens, res_lengths = tok.batch_encode(batch_seqs)
            has_padding = min(res_lengths) != max(res_lengths) or bool(
                mx.any(tokens == self._config.pad_token_id).item()
            )
            hidden = self(tokens, has_padding=has_padding)
            mx.eval(hidden)
            hidden_np = np.asarray(hidden, dtype=np.float32)
            for row_i, (orig_idx, res_len) in enumerate(
                zip(batch_indices, res_lengths, strict=True)
            ):
                results[orig_idx] = np.ascontiguousarray(
                    hidden_np[row_i, 1 : res_len + 1], dtype=np.float32
                )

        return [arr for arr in results if arr is not None]

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = DEFAULT_ESM2_MODEL_ID,
        *,
        local_dir: Path | str | None = None,
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> ESM2Model:
        """
        Download or reuse local Hugging Face ESM-2 weights into an eval-mode MLX model.

        Defaults to ``./models/esm2`` (or ``<download_dir>/esm2`` when
        ``DIFFDOCK_MLX_DOWNLOAD_DIR`` is set), never writing to ``~/.cache/huggingface/hub/``.
        When ``local_dir`` is omitted, non-default ``model_id`` values and explicit
        ``revision`` pins are isolated into subdirectories under that root.

        :param model_id: Hugging Face repository ID for ESM-2 weights.
        :param local_dir: Optional local directory to reuse or download weights into.
        :param revision: Optional Hugging Face revision (branch, tag, or commit hash).
        :param local_files_only: If ``True``, disallow network downloads.
        :return: Loaded ``ESM2Model`` in ``eval()`` mode.
        :raises ValueError: If ``model_id`` (or a provided ``revision``) is empty/invalid.
        :raises TypeError: If the loaded safetensors file is not a tensor dictionary.
        """
        from diffdock_mlx.nn.weights import (
            is_esm2_model_dir,
            is_offline_mode,
            repo_id_slug,
            resolve_esm2_model_dir,
        )

        normalized_model_id = model_id.strip()
        if not normalized_model_id:
            raise ValueError("ESM-2 model_id must be a non-empty string.")

        normalized_revision: str | None = None
        if revision is not None:
            normalized_revision = revision.strip()
            if not normalized_revision:
                raise ValueError("ESM-2 revision must be a non-empty string when provided.")

        if local_dir is not None:
            target_dir = Path(local_dir).expanduser()
        else:
            target_dir = resolve_esm2_model_dir()
            if normalized_model_id != DEFAULT_ESM2_MODEL_ID:
                target_dir = target_dir / repo_id_slug(normalized_model_id)
            if normalized_revision is not None:
                target_dir = target_dir / f"rev__{repo_id_slug(normalized_revision)}"

        if normalized_revision is None and is_esm2_model_dir(target_dir):
            config_path = str(target_dir / "config.json")
            vocab_path = str(target_dir / "vocab.txt")
            weights_path = str(target_dir / "model.safetensors")
        else:
            target_dir.mkdir(parents=True, exist_ok=True)
            offline = bool(local_files_only or is_offline_mode())
            config_path = hf_hub_download(
                repo_id=normalized_model_id,
                filename="config.json",
                revision=normalized_revision,
                local_dir=str(target_dir),
                local_files_only=offline,
            )
            vocab_path = hf_hub_download(
                repo_id=normalized_model_id,
                filename="vocab.txt",
                revision=normalized_revision,
                local_dir=str(target_dir),
                local_files_only=offline,
            )
            weights_path = hf_hub_download(
                repo_id=normalized_model_id,
                filename="model.safetensors",
                revision=normalized_revision,
                local_dir=str(target_dir),
                local_files_only=offline,
            )

        config = ESM2Config.from_json(config_path)
        tokenizer = ESM2Tokenizer.from_vocab_file(vocab_path)
        model = cls(config=config, tokenizer=tokenizer)

        raw_weights = mx.load(weights_path)
        if not isinstance(raw_weights, dict):
            raise TypeError(f"Expected dict of tensors from {weights_path}, got {type(raw_weights)}")
        mapped = map_hf_esm2_weights(raw_weights, num_layers=config.num_hidden_layers)
        del raw_weights

        model.load_weights(mapped, strict=True)
        del mapped
        model.eval()
        mx.eval(model.parameters())
        return model


__all__ = [
    "DEFAULT_ESM2_MODEL_ID",
    "DEFAULT_ESM2_VOCAB",
    "ESM2Config",
    "ESM2EncoderLayer",
    "ESM2Model",
    "ESM2SelfAttention",
    "ESM2Tokenizer",
    "map_hf_esm2_weights",
]
