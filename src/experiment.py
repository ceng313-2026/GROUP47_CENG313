"""Shared experiment setup for Assignment 2.

Assignment 2 has to be compared against the Assignment 1 baselines, so both
notebooks must use *exactly* the same data split, the same label space and the
same metric. Assignment 1 built those inline in its notebook cells; this module
turns that code into reusable functions so the Assignment 2 notebook can rebuild
an identical setup in a few lines, and so the two are guaranteed not to drift
apart.

Typical use:

    split = prepare_split(train_terms, train_seq, go)
    labels = select_label_space(split)
    scorer = Evaluator(split, labels, ia)
    scorer.run("my model", scores)      # scores: (n_val, n_labels) in [0, 1]
    scorer.table()
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import train_test_split

from .data import ASPECTS, build_label_matrix, propagate_annotations
from .utils import evaluate_predictions, results_row

# ---------------------------------------------------------------------------
# The Assignment 1 configuration. Nothing here may change in Assignment 2:
# a different split or label space would make the comparison meaningless.
# ---------------------------------------------------------------------------

SEED = 42
VAL_FRACTION = 0.2
LABELS_PER_ASPECT = {"BPO": 600, "CCO": 200, "MFO": 300}
KMER_K = 3
KNN_K = 10
MLP_HIDDEN = 512
MLP_EPOCHS = 15

# Mean IA-weighted F-max reported in section 5.5 of the Assignment 1 notebook.
# `verify_baselines` checks the reruns against these numbers.
A1_BASELINE_FMAX = {
    "Naive (term frequency)": {"BPO": 0.224, "CCO": 0.359, "MFO": 0.364, "mean": 0.316},
    "k-NN (k=10)":            {"BPO": 0.269, "CCO": 0.416, "MFO": 0.430, "mean": 0.372},
    "MLP":                    {"BPO": 0.288, "CCO": 0.479, "MFO": 0.484, "mean": 0.417},
    "MLP + propagation":      {"BPO": 0.292, "CCO": 0.482, "MFO": 0.490, "mean": 0.421},
}


# ---------------------------------------------------------------------------
# Split and label space
# ---------------------------------------------------------------------------

@dataclass
class Split:
    """The train/validation split of Assignment 1, with its label matrices."""

    sequences: pd.Series          # EntryID -> amino-acid sequence
    terms: pd.DataFrame           # propagated annotations (EntryID, term, aspect)
    protein_ids: np.ndarray       # every usable protein (sequence + at least one label)
    train_ids: np.ndarray
    val_ids: np.ndarray
    all_terms: list               # every term seen in the data, sorted
    term_aspect: dict             # term -> BPO / CCO / MFO
    Y_train_all: sparse.csr_matrix  # (n_train, n_all_terms)
    Y_val_all: sparse.csr_matrix    # (n_val,   n_all_terms)

    @property
    def train_sequences(self) -> pd.Series:
        return self.sequences.loc[self.train_ids]

    @property
    def val_sequences(self) -> pd.Series:
        return self.sequences.loc[self.val_ids]

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"value": [len(self.protein_ids), len(self.train_ids), len(self.val_ids),
                       len(self.all_terms), int(self.Y_train_all.nnz), int(self.Y_val_all.nnz)]},
            index=["usable proteins", "train proteins", "validation proteins",
                   "distinct terms", "train annotations", "validation annotations"],
        )


def prepare_split(train_terms: pd.DataFrame, train_seq: pd.DataFrame, go,
                  val_fraction: float = VAL_FRACTION, seed: int = SEED,
                  max_proteins: int | None = None, propagate: bool = True) -> Split:
    """Rebuild the Assignment 1 split (section 4 of the Assignment 1 notebook).

    Steps, in the same order and with the same seed as Assignment 1:
      1. propagate the annotations up the GO graph (true path rule),
      2. keep the proteins that have both a sequence and at least one label,
      3. hold out `val_fraction` of them with `random_state=seed`,
      4. build sparse multi-hot label matrices over every term in the data.

    `max_proteins` subsamples the proteins for a quick debugging run; leave it
    at None for the real experiment.
    """
    terms = propagate_annotations(train_terms, go) if propagate else train_terms.copy()

    sequences = train_seq.drop_duplicates("EntryID").set_index("EntryID")["sequence"]
    sequences = sequences[sequences.str.len() > 0]
    protein_ids = np.array(sorted(set(terms["EntryID"]) & set(sequences.index)))
    if max_proteins is not None and len(protein_ids) > max_proteins:
        protein_ids = np.random.default_rng(seed).choice(protein_ids, max_proteins, replace=False)

    train_ids, val_ids = train_test_split(protein_ids, test_size=val_fraction, random_state=seed)

    all_terms = sorted(terms["term"].unique())
    term_aspect = dict(zip(terms["term"], terms["aspect"]))
    return Split(
        sequences=sequences,
        terms=terms,
        protein_ids=protein_ids,
        train_ids=train_ids,
        val_ids=val_ids,
        all_terms=all_terms,
        term_aspect=term_aspect,
        Y_train_all=build_label_matrix(terms, train_ids, all_terms),
        Y_val_all=build_label_matrix(terms, val_ids, all_terms),
    )


@dataclass
class LabelSpace:
    """The terms a model actually predicts: the most frequent ones per aspect."""

    columns: np.ndarray           # indices into Split.all_terms
    terms: list                   # the terms themselves, in column order
    aspects: np.ndarray           # aspect of each kept term
    Y_train: sparse.csr_matrix    # training labels restricted to these terms
    Y_val: sparse.csr_matrix      # validation labels restricted to these terms
    counts: np.ndarray            # training proteins per kept term

    def __len__(self) -> int:
        return len(self.terms)


def select_label_space(split: Split, labels_per_aspect: dict = LABELS_PER_ASPECT) -> LabelSpace:
    """Keep the most frequent terms of each aspect, counted on the TRAINING split only.

    Counting on the training split is what keeps this honest: the validation
    proteins have no say in which terms we try to predict.
    """
    train_counts = np.asarray(split.Y_train_all.sum(axis=0)).ravel()
    all_aspects = np.array([split.term_aspect[t] for t in split.all_terms])

    columns: list[int] = []
    for aspect in ASPECTS:
        cols = np.where((all_aspects == aspect) & (train_counts > 0))[0]
        order = cols[np.argsort(-train_counts[cols], kind="stable")]
        columns.extend(order[: labels_per_aspect[aspect]])
    columns = np.array(columns)

    return LabelSpace(
        columns=columns,
        terms=[split.all_terms[j] for j in columns],
        aspects=all_aspects[columns],
        Y_train=split.Y_train_all[:, columns],
        Y_val=split.Y_val_all[:, columns],
        counts=train_counts[columns],
    )


def label_space_coverage(split: Split, labels: LabelSpace, ia: pd.Series) -> pd.DataFrame:
    """How much of the validation ground truth the chosen label space can reach.

    The IA-weighted column is the one that matters: it is the share of the
    recall denominator of the metric that is in principle reachable.
    """
    all_aspects = np.array([split.term_aspect[t] for t in split.all_terms])
    ia_all = ia.reindex(split.all_terms).fillna(0.0).to_numpy()
    val_counts = np.asarray(split.Y_val_all.sum(axis=0)).ravel()
    kept = np.zeros(len(split.all_terms), dtype=bool)
    kept[labels.columns] = True

    rows = []
    for aspect in ASPECTS:
        mask = all_aspects == aspect
        rows.append({
            "aspect": aspect,
            "terms in data": int(mask.sum()),
            "terms we predict": int((mask & kept).sum()),
            "rarest kept term (train proteins)": int(labels.counts[labels.aspects == aspect].min()),
            "annotations covered": val_counts[mask & kept].sum() / max(val_counts[mask].sum(), 1),
            "IA-weighted coverage":
                (val_counts * ia_all)[mask & kept].sum() / max((val_counts * ia_all)[mask].sum(), 1e-12),
        })
    return pd.DataFrame(rows).set_index("aspect")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@dataclass
class Evaluator:
    """Scores predictions with the competition metric and collects the results.

    Every model in Assignment 2 goes through this object, so every row of the
    final comparison table is produced by the same code on the same validation
    proteins as the Assignment 1 baselines.
    """

    split: Split
    labels: LabelSpace
    ia: pd.Series
    results: list = field(default_factory=list)
    curves: dict = field(default_factory=dict)

    def score(self, scores: np.ndarray) -> dict:
        """Full metric output for one score matrix, without recording it."""
        return evaluate_predictions(self.split.Y_val_all, self.split.all_terms,
                                    scores, self.labels.terms, self.ia, self.split.term_aspect)

    def run(self, name: str, scores: np.ndarray, keep: bool = True) -> dict:
        """Score a model, print one line and (by default) record it in the table."""
        result = self.score(scores)
        if keep:
            if name in self.curves:  # re-running a cell should not duplicate the row
                self.results = [r for r in self.results if r["model"] != name]
            self.results.append(results_row(name, result))
            self.curves[name] = result
        line = "  ".join(f"{a} {result[a]['fmax']:.4f}" for a in ASPECTS)
        print(f"{name:<42} {line}   mean {result['mean_fmax']:.4f}")
        return result

    def reference_points(self) -> dict:
        """Random scores and a perfect prediction: the floor and ceiling of this label space."""
        random_scores = np.random.default_rng(SEED).random(self.labels.Y_val.shape, dtype=np.float32)
        return {
            "random": self.run("Random scores", random_scores, keep=False)["mean_fmax"],
            "upper bound": self.run("Upper bound (perfect on kept terms)",
                                    self.labels.Y_val.toarray(), keep=False)["mean_fmax"],
        }

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.results).set_index("model")


def verify_baselines(table: pd.DataFrame, reported: dict = A1_BASELINE_FMAX,
                     tolerance: float = 0.005) -> pd.DataFrame:
    """Compare rerun baseline scores with the numbers reported in Assignment 1.

    The reruns should land on the Assignment 1 values; a visible difference
    means the split, the label space or the features are not identical and the
    comparison in this notebook would not be fair.
    """
    rows = []
    for name, expected in reported.items():
        if name not in table.index:
            continue
        got = float(table.loc[name, "Fmax mean"])
        rows.append({
            "model": name,
            "Assignment 1": expected["mean"],
            "rerun here": round(got, 3),
            "difference": round(got - expected["mean"], 4),
            "matches": abs(got - expected["mean"]) <= tolerance,
        })
    return pd.DataFrame(rows).set_index("model")
