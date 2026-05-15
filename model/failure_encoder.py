"""
failure_encoder.py — failure-chain encoders for LLaDA cross-attention.

Two encoder backends with the same `encode_batch(chains, questions, device)`
interface:

  - FailureEncoder        (MiniLM-L6-v2, 384-d, multi-chunk per chain) — legacy
  - LLaDALastEncoder      (LLaDA-8B last-token, 4096-d, single vector per chain)

Both return (embeddings: (B, T_f, D), mask: (B, T_f)) suitable for the
LLaDAFailureCrossAttention module. For LLaDALastEncoder, T_f is always 1.

LLaDALastEncoder supports two text formats (set at construction time):
  - "qchain"  : encode "Question: {q}\\n\\nSolution: {chain}"
  - "qcchain" : encode "Question: {q}\\n\\nCritique: {crit}\\n\\nSolution: {chain}"

Cache keys are critique-aware so qchain and qcchain caches don't collide.
"""

from __future__ import annotations

import hashlib
import re
from typing import Optional, Literal

import torch
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------------------------
# Hashing — must match precompute_llada_embeddings.py
# ---------------------------------------------------------------------------

def chain_key(question: str, chain: str, critique: Optional[str] = None) -> str:
    """
    Stable 16-char hash for (question, chain[, critique]).

    Backward compatible: when critique is None, produces the same key as the
    pre-qcchain version. qcchain entries get a distinct key by hashing
    "{question}\\n\\n{critique}\\n\\n{chain}".
    """
    if critique is None:
        text = f"{question}\n\n{chain}"
    else:
        text = f"{question}\n\n{critique}\n\n{chain}"
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return h[:16]


def build_encoder_text(question: str, chain: str,
                       critique: Optional[str] = None) -> str:
    """
    The single source of truth for what text the LLaDA-last encoder sees.
    Must be used by both precompute_llada_embeddings.py and live encoding.
    """
    if critique is None:
        return f"Question: {question}\n\nSolution: {chain}"
    return f"Question: {question}\n\nCritique: {critique}\n\nSolution: {chain}"


# ---------------------------------------------------------------------------
# MiniLM encoder (legacy, kept for backward compatibility)
# ---------------------------------------------------------------------------

ENCODER_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM   = 384
MIN_CHUNK_CHARS = 12


class FailureEncoder:
    """
    Frozen sentence-transformer (MiniLM-L6-v2). Chunks the chain into steps
    and embeds each chunk → (num_blocks, 384) per chain.
    """

    def __init__(self, model_name: str = ENCODER_MODEL, device: str = "cpu"):
        self.encoder = SentenceTransformer(model_name, device=device)
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad = False

    @staticmethod
    def chunk_chain(chain: str, question: str | None = None,
                    use_anchor: bool = False) -> list[str]:
        chunks = [c.strip() for c in chain.split("\n\n") if c.strip()]
        if len(chunks) < 2:
            chunks = [c.strip() for c in chain.split("\n") if c.strip()]
        if len(chunks) < 2:
            chunks = [
                c.strip()
                for c in re.split(r'(?<=[.!?])\s+', chain)
                if c.strip()
            ]
        chunks = [c for c in chunks if len(c) >= MIN_CHUNK_CHARS]
        if not chunks:
            chunks = [chain.strip() or "empty"]
        if question and use_anchor:
            q = question.strip()
            chunks = [f"Question: {q} | Step: {c}" for c in chunks]
        return chunks

    def encode(self, chain, question=None, device="cpu", use_anchor=False):
        chunks = self.chunk_chain(chain, question, use_anchor)
        return self.encoder.encode(
            chunks, convert_to_tensor=True, device=str(device),
            show_progress_bar=False,
        )

    def encode_batch(self, chains, questions=None, device="cpu",
                     use_anchor=False, **_kwargs):
        if questions is None:
            questions = [None] * len(chains)
        assert len(chains) == len(questions)

        per_chain = [
            self.encode(c, q, device=device, use_anchor=use_anchor)
            for c, q in zip(chains, questions)
        ]
        max_blocks = max(e.shape[0] for e in per_chain)
        N = len(per_chain)

        embeddings = torch.zeros(N, max_blocks, EMBEDDING_DIM, device=device)
        mask = torch.ones(N, max_blocks, dtype=torch.bool, device=device)
        for i, e in enumerate(per_chain):
            n = e.shape[0]
            embeddings[i, :n, :] = e
            mask[i, :n] = False
        return embeddings, mask

    @staticmethod
    def make_attn_bias(mask, dtype=torch.float32):
        bias = torch.zeros(
            mask.shape[0], 1, 1, mask.shape[1],
            dtype=dtype, device=mask.device,
        )
        bias.masked_fill_(mask.unsqueeze(1).unsqueeze(2), torch.finfo(dtype).min)
        return bias


# ---------------------------------------------------------------------------
# LLaDA-last encoder (the new path)
# ---------------------------------------------------------------------------

LLADA_LAST_DIM = 4096  # LLaDA-8B d_model


class LLaDALastEncoder:
    """
    Returns the LLaDA-8B last-token hidden state of a question+chain context
    as a single 4096-dim vector.

    Text formats:
      qchain  : "Question: {q}\\n\\nSolution: {chain}"
      qcchain : "Question: {q}\\n\\nCritique: {crit}\\n\\nSolution: {chain}"

    Two modes (either or both can be active):
      - Cache mode  : look up embedding by (q, chain[, critique]) hash.
      - Live mode   : run LLaDA forward on the fly. Required for inference
                      because freshly-generated chains aren't in any cache.

    Cache and live mode both use the same `build_encoder_text` and
    `chain_key` helpers so that a key computed by precompute_llada_embeddings.py
    is identical to what's computed at training/inference time.
    """

    EMBEDDING_DIM = LLADA_LAST_DIM

    def __init__(
        self,
        cache_path: Optional[str] = None,
        llada_model=None,
        llada_tokenizer=None,
        max_length: int = 2048,
        text_format: Literal["qchain", "qcchain"] = "qchain",
        verbose: bool = True,
    ):
        assert text_format in ("qchain", "qcchain"), \
            f"Unknown text_format: {text_format}"
        self._text_format = text_format

        self._cache = None
        if cache_path is not None:
            payload = torch.load(cache_path, map_location="cpu",
                                 weights_only=False)
            self._cache = payload["embeddings"]
            assert payload.get("dim", LLADA_LAST_DIM) == LLADA_LAST_DIM, \
                f"Cache dim {payload['dim']} != expected {LLADA_LAST_DIM}"
            # Sanity-check format compatibility if cache stores it
            cache_fmt = payload.get("text_format", "qchain")
            if cache_fmt != text_format:
                print(f"  WARNING: cache text_format='{cache_fmt}' but "
                      f"encoder text_format='{text_format}'. Key lookups "
                      f"will miss; falling through to live encoding.")
            if verbose:
                print(f"  LLaDALastEncoder: loaded {payload['n_chains']} cached "
                      f"embeddings from {cache_path} (text_format={cache_fmt})")

        self._model = llada_model
        self._tokenizer = llada_tokenizer
        self._max_length = max_length
        self._n_live_calls = 0
        self._n_cache_hits = 0

        if self._cache is None and self._model is None:
            raise ValueError(
                "LLaDALastEncoder needs at least one of: a cache_path, or "
                "(llada_model + llada_tokenizer) for live encoding."
            )

    @torch.no_grad()
    def _encode_live(self, question: str, chain: str,
                     critique: Optional[str], device) -> torch.Tensor:
        """Run LLaDA forward once; return (4096,) last-token hidden state."""
        if self._model is None or self._tokenizer is None:
            raise KeyError(
                "Chain not in cache and no live model available. "
                "Either include this chain in the precompute pass or pass "
                "the loaded LLaDA model/tokenizer to LLaDALastEncoder."
            )
        text = build_encoder_text(question, chain, critique)
        enc = self._tokenizer(
            text, return_tensors="pt",
            truncation=True, max_length=self._max_length,
            add_special_tokens=False,
        ).to(device)

        # Save and restore training state so we don't disturb the outer loop.
        was_training = self._model.training
        self._model.eval()
        try:
            out = self._model(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                output_hidden_states=True,
                return_dict=True,
                failure_embeddings=None,
            )
        finally:
            if was_training:
                self._model.train()

        h = out.hidden_states[-1]
        valid_len = int(enc["attention_mask"].sum().item())
        last_idx = max(0, valid_len - 1)
        return h[0, last_idx, :].float()

    def encode_batch(
        self,
        chains: list[str],
        questions: Optional[list[str]] = None,
        critiques: Optional[list[Optional[str]]] = None,
        device: str = "cpu",
        **_kwargs,  # accept use_anchor etc. for interface compatibility
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode a batch of chains, optionally with paired critiques (qcchain mode).

        For qchain mode, `critiques` is ignored (caller can pass None).
        For qcchain mode, `critiques` must be a list of strings (one per chain);
        if the encoder is in qcchain mode and critiques is None, this raises.
        """
        if questions is None:
            raise ValueError("LLaDALastEncoder requires per-chain questions.")
        assert len(chains) == len(questions), \
            f"len(chains)={len(chains)} != len(questions)={len(questions)}"

        if self._text_format == "qcchain":
            if critiques is None:
                raise ValueError(
                    "LLaDALastEncoder in qcchain mode requires per-chain "
                    "critiques. Pass critiques=[...] to encode_batch()."
                )
            assert len(critiques) == len(chains), \
                f"len(critiques)={len(critiques)} != len(chains)={len(chains)}"
        else:
            critiques = [None] * len(chains)

        embs = []
        for q, c, crit in zip(questions, chains, critiques):
            key = chain_key(q, c, crit)
            if self._cache is not None and key in self._cache:
                emb = self._cache[key].to(device)
                self._n_cache_hits += 1
            else:
                emb = self._encode_live(q, c, crit, device)
                self._n_live_calls += 1
            embs.append(emb)

        # Stack to (B, 4096), then add singleton T_f=1 axis: (B, 1, 4096)
        embeddings = torch.stack(embs, dim=0).unsqueeze(1).to(device)
        # All positions are valid (no padding) since T_f=1 always.
        mask = torch.zeros(len(chains), 1, dtype=torch.bool, device=device)
        return embeddings, mask

    @staticmethod
    def make_attn_bias(mask: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
        # Identical to FailureEncoder.make_attn_bias — kept here so callers
        # can use either encoder class interchangeably.
        return FailureEncoder.make_attn_bias(mask, dtype=dtype)

    @property
    def text_format(self) -> str:
        return self._text_format

    def stats(self) -> dict:
        return {"cache_hits": self._n_cache_hits,
                "live_calls": self._n_live_calls,
                "text_format": self._text_format}