"""Protein language model features for Assignment 2.

Assignment 1 represented a protein by the TF-IDF of its 3-mers: two proteins
only look alike there when their letters overlap. This module replaces that
representation with embeddings from **ESM-2** (Lin et al., 2023), a transformer
trained on millions of UniRef sequences with a masked-residue objective. Its
hidden states encode the structural and functional context of each residue, so
proteins with a related function end up close together even when their
sequences differ.

A protein is represented by the mean of its residue embeddings (mean pooling
over the real residues, ignoring padding and the special tokens).

    featurizer = ESM2Featurizer(cache_path="data/esm2_train.npz")
    X = featurizer.embed(split.train_sequences)     # (n_proteins, 480) float32

Embedding the whole training set takes a while, so `cache_path` stores the
result and later runs reuse it (the cache records the model and the protein ids
it was built from and refuses to load if either changed).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

# Checkpoints we use, smallest first. The number of parameters drives both the
# embedding width and how long the pass over the data takes.
ESM2_MODELS = {
    "8M":   ("facebook/esm2_t6_8M_UR50D", 320),
    "35M":  ("facebook/esm2_t12_35M_UR50D", 480),
    "150M": ("facebook/esm2_t30_150M_UR50D", 640),
    "650M": ("facebook/esm2_t33_650M_UR50D", 1280),
}

DEFAULT_MODEL = ESM2_MODELS["35M"][0]


class ESM2Featurizer:
    """Mean-pooled ESM-2 embeddings of protein sequences.

    Parameters
    ----------
    model_name : HuggingFace checkpoint, or a key of `ESM2_MODELS` ("35M", ...).
    max_length : residues kept per sequence. ESM-2 was trained on 1024-token
        windows; long proteins are truncated, which costs little because the
        pooled vector is dominated by the N-terminal domains anyway.
    batch_size : the largest number of sequences per forward pass.
    max_tokens_per_batch : the real limit. Attention memory grows with the
        square of the sequence length, so a batch of 32 short peptides is
        cheap while a batch of 32 proteins of 1,022 residues is not. Batches
        are therefore filled up to this many residues (longest sequence in the
        batch x number of sequences) and cut short when that is reached, which
        keeps memory roughly constant instead of exploding on the long tail.
        Attention needs memory proportional to (longest residues)^2 x
        (sequences), so the budget has to be modest for the long tail: 16,384
        means 16 sequences of 1,024 residues, or 512 short peptides. A batch
        that still runs out of memory is split in half and retried, so a bad
        guess costs time and not the whole run.
    device : "cuda", "cpu" or None to pick automatically.
    cache_path : optional .npz file used to store and reuse the embeddings.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, max_length: int = 1022,
                 batch_size: int = 32, max_tokens_per_batch: int = 16_384,
                 device: str | None = None,
                 cache_path: str | Path | None = None, verbose: bool = True):
        if model_name in ESM2_MODELS:
            model_name = ESM2_MODELS[model_name][0]
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.max_tokens_per_batch = max_tokens_per_batch
        self.cache_path = Path(cache_path) if cache_path else None
        self.verbose = verbose
        self._device = device
        self._model = None
        self._tokenizer = None

    # -- model loading ------------------------------------------------------

    @property
    def device(self) -> str:
        if self._device is None:
            import torch
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        return self._device

    def _load(self):
        """Load the checkpoint on first use (so constructing the object is cheap)."""
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        if self.verbose:
            print(f"loading {self.model_name} on {self.device} ...", flush=True)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        # add_pooling_layer=False: we pool the residue embeddings ourselves, and
        # the checkpoint has no trained pooler, so loading one would add a
        # randomly initialised module we never use.
        model = AutoModel.from_pretrained(self.model_name, add_pooling_layer=False)
        model.eval().to(self.device)
        if self.device == "cuda":
            model.half()          # fp16: twice as fast, no measurable loss for pooled features
        self._model = model
        if self.verbose:
            n_params = sum(p.numel() for p in model.parameters())
            print(f"  {n_params / 1e6:.0f}M parameters, embedding width {model.config.hidden_size}", flush=True)

    @property
    def n_features(self) -> int:
        self._load()
        return int(self._model.config.hidden_size)

    # -- embedding ----------------------------------------------------------

    def _embed_batch(self, sequences: list[str]) -> np.ndarray:
        import torch

        tokens = self._tokenizer(sequences, return_tensors="pt", padding=True,
                                 truncation=True, max_length=self.max_length)
        tokens = {k: v.to(self.device) for k, v in tokens.items()}
        with torch.inference_mode():
            hidden = self._model(**tokens).last_hidden_state      # (B, L, H)

        # Mean pooling over the real residues only. The attention mask also
        # covers <cls> and <eos>, which are not residues, so they are removed
        # from the mask before averaging.
        mask = tokens["attention_mask"].clone()
        mask[:, 0] = 0                                            # <cls>
        lengths = tokens["attention_mask"].sum(dim=1) - 1
        mask[torch.arange(mask.shape[0], device=mask.device), lengths] = 0   # <eos>

        mask = mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return pooled.float().cpu().numpy()

    def embed(self, sequences, ids=None, use_cache: bool = True) -> np.ndarray:
        """Embed a collection of sequences, in the order they are given.

        `sequences` may be a pandas Series indexed by protein id (then `ids`
        is taken from the index) or any iterable of strings.
        """
        if isinstance(sequences, pd.Series):
            ids = list(sequences.index) if ids is None else list(ids)
            sequences = list(sequences.to_numpy())
        else:
            sequences = list(sequences)
            ids = list(ids) if ids is not None else [str(i) for i in range(len(sequences))]

        if use_cache:
            cached = self._load_cache(ids)
            if cached is not None:
                if self.verbose:
                    print(f"loaded {cached.shape[0]:,} cached embeddings from {self.cache_path}", flush=True)
                return cached

        self._load()

        # Batching sequences of similar length together removes most of the
        # padding, which is where the time would otherwise go.
        order = np.argsort([len(s) for s in sequences], kind="stable")
        out = np.zeros((len(sequences), self.n_features), dtype=np.float32)

        start = time.time()
        done = 0
        for batch_number, index in enumerate(self._batches(order, sequences)):
            self._embed_into(out, index, sequences)
            done += len(index)
            if self.verbose and batch_number % 100 == 0:
                elapsed = time.time() - start
                rate = done / max(elapsed, 1e-9)
                print(f"  {done:>7,} / {len(order):,} sequences  "
                      f"({elapsed:.0f} s, {rate:.0f} seq/s, "
                      f"eta {(len(order) - done) / max(rate, 1e-9):.0f} s)", flush=True)
        if self.verbose:
            print(f"embedded {len(order):,} sequences in {time.time() - start:.0f} s", flush=True)

        if use_cache:
            self._save_cache(ids, out)
        return out

    @staticmethod
    def _is_out_of_memory(error: BaseException) -> bool:
        return "out of memory" in str(error).lower()

    def _embed_into(self, out: np.ndarray, index: np.ndarray, sequences: list[str]) -> None:
        """Embed one batch, halving it and retrying if the GPU runs out of memory.

        The length-sorted batches put the longest proteins last, where memory
        is tightest; without this a single oversized batch would throw away
        the whole pass.
        """
        try:
            out[index] = self._embed_batch([sequences[i] for i in index])
            return
        except Exception as error:
            if not self._is_out_of_memory(error) or len(index) == 1:
                raise
            if self.verbose:
                print(f"  out of memory on a batch of {len(index)}; splitting it", flush=True)

        import torch
        torch.cuda.empty_cache()
        middle = len(index) // 2
        self._embed_into(out, index[:middle], sequences)
        self._embed_into(out, index[middle:], sequences)

    def _batches(self, order: np.ndarray, sequences: list[str]):
        """Group the (length-sorted) indices into batches of bounded cost.

        A batch is closed when it reaches `batch_size` sequences or when
        `longest sequence x sequences` would pass `max_tokens_per_batch`.
        """
        batch: list[int] = []
        longest = 0
        for i in order:
            length = min(len(sequences[i]), self.max_length) + 2   # <cls> and <eos>
            new_longest = max(longest, length)
            if batch and (len(batch) + 1 > self.batch_size
                          or new_longest * (len(batch) + 1) > self.max_tokens_per_batch):
                yield np.array(batch)
                batch, longest = [], 0
                new_longest = length
            batch.append(i)
            longest = new_longest
        if batch:
            yield np.array(batch)

    # -- cache --------------------------------------------------------------

    def _load_cache(self, ids) -> np.ndarray | None:
        if self.cache_path is None or not self.cache_path.exists():
            return None
        try:
            with np.load(self.cache_path, allow_pickle=False) as bundle:
                if str(bundle["model"]) != self.model_name:
                    return None
                if not np.array_equal(bundle["ids"], np.asarray(ids, dtype=str)):
                    return None
                return bundle["X"]
        except Exception as error:          # a truncated or unreadable cache is not fatal
            print(f"ignoring unusable cache {self.cache_path}: {error}")
            return None

    def _save_cache(self, ids, X: np.ndarray) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.cache_path, X=X, ids=np.asarray(ids, dtype=str),
                            model=np.asarray(self.model_name))
        if self.verbose:
            size = self.cache_path.stat().st_size / 1e6
            print(f"cached embeddings in {self.cache_path} ({size:.0f} MB)", flush=True)
