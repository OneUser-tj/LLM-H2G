# LLM-H2G

This directory contains the source code accompanying the manuscript
"LLM-H2G: biomedical semantic-enhanced hypergraph contrastive learning for
herb--disease association prediction".

LLM-H2G predicts herb--disease associations by combining large language
model-derived biomedical entity semantics with enhanced heterogeneous
hypergraph propagation over herbs, compounds, targets and diseases. The code
includes model definitions, data loading utilities, training routines,
ablation experiments, parameter tuning scripts and case-study analysis scripts.

## Directory Layout

```text
llm_h2g/
  data/        Dataset loading, splitting and entity-name table utilities
  encoders/    Biomedical language-model and feature projection modules
  losses/      Contrastive learning losses
  models/      LLM-H2G model, hypergraph layers and baseline components
  scripts/     Training, ablation, tuning and case-analysis entry points
  utils/       Configuration, metrics, I/O and reproducibility helpers
  training.py  Shared training loop
```

## Installation

From the parent `src/` directory, create a Python environment and install the
required packages:

```bash
pip install -r llm_h2g/requirements.txt
```

The main dependencies are PyTorch, NumPy, pandas, scikit-learn, Transformers,
tqdm and PyYAML.

## Expected Data Format

The data loader expects a dataset directory or archive containing the following
relation and feature files:

```text
H_C.txt
C_P.txt
P_D.txt
H_D.txt
negativehdlist.txt
compound_embedding-64.txt
protein_low.txt
```

Optional entity-name tables can be supplied as CSV files with two columns:

```csv
id,name
29,Panax ginseng
```

Biomedical language-model embeddings are precomputed once and cached before
training. Large raw databases and pretrained language-model weights are not
included in this directory and should be downloaded from their original public
sources.

## Main Entry Points

Run a lightweight environment check:

```bash
python -m llm_h2g.scripts.smoke_test --config configs/default.yaml
```

Precompute semantic embeddings:

```bash
python -m llm_h2g.scripts.precompute_pubmedbert --config configs/default.yaml
```

Train LLM-H2G:

```bash
python -m llm_h2g.scripts.train --config configs/default.yaml --model llm_h2g
```

Run ablation experiments:

```bash
python -m llm_h2g.scripts.run_ablation --config configs/default.yaml
```

Run case-study analysis:

```bash
python -m llm_h2g.scripts.run_case_analysis --config configs/default.yaml
```

## Reproducibility Notes

The manuscript experiments use five-fold stratified cross-validation with a
fixed random seed of 2026 and a 1:1 positive-to-negative sampling ratio. The
reported values are means and standard deviations over the five folds. Dataset
paths, hyperparameters and output locations should be set in the configuration
file used for each experiment.

## Citation

If you use this code, please cite the accompanying LLM-H2G manuscript.
