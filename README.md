# GROUP47_CENG313 — CAFA 6 Protein Function Prediction

Course project for **CENG313 Introduction to Data Science** (group **47**).

**Kaggle competition:** [CAFA 6 Protein Function Prediction](https://www.kaggle.com/competitions/cafa-6-protein-function-prediction)
— predicting the Gene Ontology (GO) terms of a protein from its amino-acid sequence.

**Current Kaggle score:** not available — the competition closed on 1 June 2026 and the Kaggle API
reports `submissions_disabled: true`, so no submission can be scored
(see [Kaggle submission history](#kaggle-submission-history)).

**Current held-out score:** mean IA-weighted F-max **0.502** (Assignment 2 proposed solution:
ESM-2 embeddings + MLP + GO propagation, wide BPO label space). The best Assignment 1 baseline was 0.421.
The notebook was re-run on a second machine and every model agreed to within 0.001
(see [Reproduction on a second machine](#reproduction-on-a-second-machine)).

> The competition is closed and late submissions are not accepted, so all models are evaluated on a
> held-out 20% split of the training data (`random_state=42`) with the competition metric.

## Group members

| Name | Student ID | GitHub username |
|---|---|---|
| Ekin Boran İBİLİ | 23118080073 | gecerpiyon |
| Berat DEMİR | 23118080762 | BeratDemir2 |

## The competition

Proteins carry out most of the work in a cell, but only a small share of the known protein sequences
has an experimentally confirmed function. CAFA (Critical Assessment of Functional Annotation) asks
participants to predict these functions computationally.

- **Input:** the amino-acid sequence of a protein (a string over 20 letters) and its species.
- **Output:** a score in (0, 1] for each GO term the protein might have. One protein has many terms, so
  this is a multi-label problem with tens of thousands of possible labels.
- **Three sub-ontologies**, evaluated separately: Molecular Function (MFO), Biological Process (BPO)
  and Cellular Component (CCO).
- **Hierarchy:** GO terms form a directed acyclic graph. A term implies all of its ancestors.
- **Metric:** protein-centric F-max, weighted by the information accretion (IA) of each term and
  averaged over the three sub-ontologies. Rare, specific terms count more than generic ones.

## Dataset

| File | Content |
|---|---|
| `train_sequences.fasta` | amino-acid sequences of the training proteins |
| `train_terms.tsv` | ground truth: protein id, GO term, aspect |
| `train_taxonomy.tsv` | species (NCBI taxon id) of each training protein |
| `go-basic.obo` | the Gene Ontology graph |
| `IA.tsv` | information accretion weight of each GO term |
| `testsuperset.fasta` | sequences to predict |
| `testsuperset-taxon-list.tsv` | species names of the test set |

Key numbers (from section 2 of the Assignment 1 notebook):

| Quantity | Value |
|---|---|
| Training proteins | 82,404 |
| Annotation rows (protein, GO term) | 537,027 (3,564,990 after propagation) |
| Distinct GO terms in train | 26,125 (29,386 after propagation) |
| Species in train | 1,381 |
| Test proteins | 224,309 (8,453 species) |
| Missing values / duplicate ids | none |

**How to download the data.** The data is not stored in this repository (`data/` is in `.gitignore`).
Join the competition on Kaggle and accept its rules, create an API key file (`kaggle.json`), and run the
data cell of the notebook: it calls `kaggle competitions download -c cafa-6-protein-function-prediction`
and unzips the files into `data/`. Alternatively download the files by hand from the competition's *Data*
tab and unzip them into `data/`.

## Repository layout

```
GROUP47_CENG313/
├── README.md
├── assignment1_eda_baseline.ipynb   Assignment 1: EDA and baseline models
├── assignment2_solution.ipynb       Assignment 2: proposed solution
├── requirements.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data.py        loading FASTA / TSV files, GO graph, label propagation, label matrices
│   ├── models.py      k-mer featuriser and the baseline models
│   ├── features.py    ESM-2 protein language model embeddings (Assignment 2)
│   ├── experiment.py  the Assignment 1 split, label space and evaluator, reused by Assignment 2
│   └── utils.py       plot style, competition metric (IA-weighted F-max), submission writer
├── submissions/       screenshots of Kaggle submission scores
└── data/              not committed (downloaded from Kaggle)
```

The notebooks import everything reusable from `src/`.

## Approach

### Assignment 1 — EDA and baselines

**Data overview and EDA** (notebook sections 2–3): shapes, data types, missing values and duplicates;
sequence length and outliers, amino-acid composition, species distribution, labels per aspect and per
protein, GO hierarchy and label propagation, long tail of term frequencies, IA weights, relationships
between sequence length / species and the labels, train/test comparison.

**Preprocessing** (section 4): labels are propagated up the GO graph; 20% of the labelled training proteins are held out
for validation (random split, seed 42); only the most frequent terms of each aspect are predicted
(600 BPO, 200 CCO, 300 MFO), while recall is still measured against all true terms.

**Baselines:**

| Model | Description |
|---|---|
| Naive | training frequency of each term, identical for every protein |
| k-NN | label transfer from the 10 most similar training sequences (cosine on 3-mer TF-IDF) |
| MLP | one hidden layer (512 units) on 3-mer TF-IDF, one sigmoid output per term |
| MLP + propagation | MLP scores made consistent with the GO hierarchy |

### Assignment 2 — proposed solution

Assignment 1 described a protein by counting its 3-letter substrings, which only makes two proteins
look alike when their letters are alike. The proposed solution replaces that representation with
embeddings from **ESM-2**, a protein language model trained on millions of sequences, in which
proteins of similar function end up close together even when their sequences differ. The GO
propagation, the 20% split (`random_state=42`), the label space and the metric are kept exactly as
they were, so any change in the score comes from the representation and not from the setup; the
shared code for that lives in `src/experiment.py` and the Assignment 1 baselines are re-run inside
the Assignment 2 notebook to confirm they reproduce the numbers below.

The embeddings are standardised before the MLP and the predictions are made consistent with the GO
hierarchy afterwards; both steps are measured separately. Finally the Biological Process label space
is widened from 600 to 1,500 terms, which is the only place where the Assignment 1 configuration is
changed on purpose: the metric divides by every true annotation, so a term that is never predicted is
recall that cannot be earned.

On the same held-out proteins this lifts the mean IA-weighted F-max from 0.421 to **0.502**, an
improvement of about 19%. Training also became about three times faster, because 480 dense values
replace 8,130 sparse counts.

| Step | Mean F-max | Change |
|---|---|---|
| Best Assignment 1 baseline (MLP + propagation) | 0.421 | |
| Swap 3-mer TF-IDF for ESM-2 | 0.485 | +0.064 |
| Standardise the embeddings | 0.498 | +0.013 |
| Widen the BPO label space (600 → 1,500) | 0.502 | +0.004 |

Almost the whole gain comes from the representation. Widening the label space raised the reachable
BPO recall from 0.608 to 0.756 but the score by only 0.015, because the added terms are rare by
construction and the network has too few examples to learn them.

## Results

Held-out validation set: 20% of the training proteins (16,481 proteins), scored with the competition
metric. Every row comes from one run of the Assignment 2 notebook (its section 5): the four
Assignment 1 baselines are re-run there (section 2.3) rather than quoted, and section 2.4 confirms
that they reproduce the Assignment 1 numbers, so all ten figures are measurements taken under the
same conditions.

| | Model | BPO | CCO | MFO | Mean |
|---|---|---|---|---|---|
| Assignment 1 | Naive (term frequency) | 0.224 | 0.359 | 0.364 | 0.316 |
| Assignment 1 | k-NN (k=10) | 0.269 | 0.416 | 0.430 | 0.372 |
| Assignment 1 | MLP | 0.288 | 0.478 | 0.484 | 0.417 |
| Assignment 1 | MLP + propagation | 0.291 | 0.482 | 0.490 | 0.421 |
| Assignment 2 | ESM-2 + MLP | 0.335 | 0.541 | 0.568 | 0.481 |
| Assignment 2 | ESM-2 + MLP + propagation | 0.337 | 0.544 | 0.574 | 0.485 |
| Assignment 2 | ESM-2 (scaled) + MLP | 0.345 | 0.552 | 0.579 | 0.492 |
| Assignment 2 | ESM-2 (scaled) + MLP + propagation | 0.349 | 0.556 | 0.588 | 0.498 |
| Assignment 2 | ESM-2 (scaled) + MLP [wide] | 0.358 | 0.548 | 0.578 | 0.495 |
| Assignment 2 | **ESM-2 (scaled) + MLP + propagation [wide]** | **0.364** | **0.553** | **0.587** | **0.502** |

For reference: random scores give 0.056, and a perfect prediction of the 1,100 terms of the narrow
label space would give 0.873.

**Main findings.** The naive baseline is already strong (0.316) because a few generic GO terms occur
in most proteins, which is why it is the bar every other model has to clear. Changing how a protein
is described matters far more than anything else we tried: with the classifier, the split, the label
space and the metric all unchanged, ESM-2 embeddings lift the mean F-max by 0.064 in one step.
Molecular Function gains the most (0.490 → 0.588), because what a protein physically does is what a
sequence model has the best chance of seeing. Biological Process stays the hardest aspect
(0.292 → 0.364): it has the largest vocabulary, the deepest terms and the longest tail, and even
after widening, a quarter of its IA-weighted ground truth is in terms we never predict.

### Reproduction on a second machine

The notebook was written and run on one member's computer. To check that the results do not depend on
that machine, the committed notebook was then re-run **unchanged** on Kaggle Notebooks: a different
operating system, a different GPU and a different Python stack, with the data downloaded fresh from
the competition rather than reused.

| | Machine A (development) | Machine B (independent re-run) |
|---|---|---|
| Operating system | Windows | Linux 6.18 (Kaggle Notebooks) |
| GPU | local NVIDIA GPU | Tesla T4 |
| Python | not recorded | 3.13.16 |
| Key libraries | not recorded | torch 2.11.0+cu130, scikit-learn 1.6.1, transformers 5.20.2 |
| ESM-2 pass over the 82,404 proteins | about 10 minutes | 635 seconds |
| Total runtime | about 1 hour | 35 minutes |

| Model | Machine A | Machine B | Difference |
|---|---|---|---|
| Naive (term frequency) | 0.316 | 0.316 | 0.000 |
| k-NN (k=10) | 0.372 | 0.371 | 0.001 |
| MLP | 0.417 | 0.416 | 0.001 |
| MLP + propagation | 0.421 | 0.420 | 0.001 |
| ESM-2 + MLP | 0.481 | 0.481 | 0.000 |
| ESM-2 + MLP + propagation | 0.485 | 0.485 | 0.000 |
| ESM-2 (scaled) + MLP | 0.492 | 0.492 | 0.000 |
| ESM-2 (scaled) + MLP + propagation | 0.498 | 0.498 | 0.000 |
| ESM-2 (scaled) + MLP [wide] | 0.495 | 0.494 | 0.001 |
| ESM-2 (scaled) + MLP + propagation [wide] | 0.502 | 0.501 | 0.001 |

No model moves by more than 0.001, and the ranking is identical. Differences of this size are
expected rather than worrying: the embeddings are computed in half precision on the GPU, and two
different GPUs with different library versions do not sum floating-point numbers in exactly the same
order. The notebook's own check in section 2.4 also passed on the second machine, so the Assignment 1
baselines reproduce there too.

The conclusions therefore do not rest on one machine. The headline numbers quoted everywhere else in
this README and in the notebook are Machine A's, because that is the run committed to this repository.

### How our score relates to the competition leaderboard

It does not, directly, and the difference is worth stating because the two numbers look comparable
and are not. The top of the CAFA 6 private leaderboard is 0.524, the runner-up 0.487 and the tenth
place 0.425 (read from the competition leaderboard on 29 December 2026). Our 0.502 is measured on a
random 20% of the *training* proteins, while a leaderboard score is measured on the real test set:
annotations that did not exist when the training data was frozen, for 224,309 proteins from 8,453
species, many of them from species we never saw.

Predicting held-out proteins drawn from the same period and the same distribution is an easier
problem than predicting what will be discovered next. So the right reading of our 0.502 is not
"competitive with the winners" but "the held-out split flatters every model measured on it,
including ours". The ranking between our own models is still meaningful, because all of them were
measured the same way; only the comparison with the leaderboard is not.

## How to run

### Google Colab (recommended)

1. Open `assignment1_eda_baseline.ipynb` or `assignment2_solution.ipynb` in Colab
   (*File → Open notebook → GitHub*). The first code cell clones this repository so that `src/` can be
   imported; it already points at `https://github.com/ceng313-2026/GROUP47_CENG313.git`.
2. Accept the competition rules once on the Kaggle competition page, then create an API key file
   (*Kaggle → Settings → API → Legacy API Credentials → Create Legacy API Key*). The data cell asks you
   to upload the resulting `kaggle.json`.
3. For `assignment2_solution.ipynb`, select a GPU first (*Runtime → Change runtime type → T4 GPU*).
   Assignment 1 needs no GPU.
4. *Runtime → Run all*.

**Runtime.** Assignment 1 takes about 25 minutes. Assignment 2 takes roughly an hour: the ESM-2 pass
over the 82,404 training proteins is about 10 minutes on a GPU (and many hours without one), and the
rest is the five MLP trainings, which run on the CPU. The embeddings are cached in
`data/esm2_35M_train.npz`, so a second run of the notebook skips the GPU step entirely.

### Local

```bash
git clone https://github.com/ceng313-2026/GROUP47_CENG313.git
cd GROUP47_CENG313
pip install -r requirements.txt
# put kaggle.json in ~/.kaggle/ , or place the unzipped competition files in ./data
jupyter notebook assignment2_solution.ipynb
```

The data directory can be changed with the environment variable `CAFA6_DATA_DIR`. For a quick test run
of Assignment 1, set `MAX_PROTEINS = 5000` in the configuration cell of its section 4.

## Kaggle submission history

No submission could be scored: the competition closed on 1 June 2026 and does not accept late
submissions. We established this three ways — the *Late Submission* button on the competition page is
disabled (screenshot in `submissions/`), an upload through the Kaggle API was rejected with
`400 Bad Request` and registered no submission (screenshot in `submissions/`), and the competition
metadata returned by the Kaggle API reports `submissions_disabled: true`.

| Date | Model | Held-out F-max (mean) | Kaggle public | Kaggle private | Notes |
|---|---|---|---|---|---|
| 2026-11-13 | MLP + propagation (Assignment 1 baseline) | 0.421 | not available | not available | Late submission attempted and rejected; see `submissions/` and section 6 of the Assignment 1 notebook. |
| 2026-12-28 | ESM-2 (scaled) + MLP + propagation, wide label space (Assignment 2) | 0.502 | not available | not available | Submissions still disabled; evaluated on the held-out split, as the course instructions allow. |

## Progress log

| Date | What was done |
|---|---|
| 2026-11-10 | Studied the competition, its data files and the evaluation metric; planned Assignment 1 |
| 2026-11-13 | Created the repository and the README; joined the course organization and the Kaggle competition |
| 2026-11-13 | Added the source modules (`src/`) and the Assignment 1 notebook; transferred the repository to `ceng313-2026` |
| 2026-11-13 | Ran the notebook on the full data (EDA, preprocessing, three baselines), wrote the interpretations |
| 2026-11-13 | Tried a Kaggle late submission (rejected, competition closed); reported the held-out evaluation instead |
| 2026-12-27 | Started Assignment 2: moved the Assignment 1 split, label space and evaluator into `src/experiment.py` and added the Assignment 2 notebook, which rebuilds that setup and re-runs the baselines to verify it |
| 2026-12-27 | Added `src/features.py`: ESM-2 embeddings with length-sorted batching, fp16 on GPU and an on-disk cache; wrote section 3 of the notebook (the proposed solution) |
| 2026-12-28 | Widened the BPO label space (section 4), wrote the comparison and the conclusion, and ran the whole notebook end to end |
| 2026-12-29 | Updated the README with the Assignment 2 results; confirmed from the competition API that submissions are closed and put our score in context against the leaderboard |
| 2026-12-30 | Re-ran the committed notebook unchanged on a second machine (Kaggle Notebooks, Linux, Tesla T4) and recorded the comparison; every model agrees to within 0.001 |

## References

- CAFA 6 competition page: https://www.kaggle.com/competitions/cafa-6-protein-function-prediction
- Gene Ontology: http://geneontology.org
- ESM-2, the protein language model used in Assignment 2: Lin et al., *Evolutionary-scale prediction
  of atomic-level protein structure with a language model*, Science 379 (2023).
  Checkpoint: `facebook/esm2_t12_35M_UR50D` on Hugging Face, used frozen, without fine-tuning.
- Idea adapted from: using a pretrained protein language model as a frozen feature extractor is the
  standard approach in this competition; we read about it in public CAFA write-ups such as
  https://nihalsulaiman.blogspot.com/2026/01/cafa-6-protein-function-prediction-bio.html, which is
  also the source of the baseline scores quoted in section 6 of the Assignment 1 notebook. Our
  implementation in `src/features.py` is our own; no Kaggle notebook or cell was copied.
- Libraries: NumPy, pandas, SciPy, scikit-learn, Matplotlib; PyTorch and Hugging Face Transformers
  for ESM-2; Kaggle API for the data download.
- AI assistance: Claude (Anthropic) was used to help write the code in `src/`, the notebook and its text.
  No Kaggle notebook or cell was copied.
