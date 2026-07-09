# Source Code for LLM-H2G

This directory is the open-source code package accompanying the LLM-H2G
manuscript.

- `llm_h2g/`: Python package containing models, losses, data loaders, training
  code and analysis scripts.
- `configs/`: example configuration files for TCM-suite, Ethnobotany, tuning
  and case-study experiments.

Run commands from this `src/` directory so that Python can resolve the
`llm_h2g` package:

```bash
pip install -r llm_h2g/requirements.txt
python -m llm_h2g.scripts.smoke_test --config configs/default.yaml
python -m llm_h2g.scripts.train --config configs/default.yaml --model llm_h2g
```

Large raw datasets, pretrained language-model weights and trained checkpoints
are not bundled here. They should be downloaded or generated according to the
data sources and preprocessing steps described in the manuscript.
