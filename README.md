# 🧬 ecGEM-RL

**Molecular-to-Systems Learning: Reinforcement Learning for Metabolic Feedback-Guided Enzyme Kinetic Prediction**

ecGEM-RL connects a probabilistic enzyme kinetic predictor to an enzyme-constrained genome-scale metabolic model. Protein and substrate features define a Gaussian policy over log-turnover numbers; growth, exchange-flux, and proteome feedback guide updates to the shared predictor.

## ✨ What is included

- **Molecular prediction:** frozen ESM-2 embeddings, Morgan fingerprints, and a Gaussian MLP.
- **Mechanistic feedback:** a yeast ecGEM with enzyme-capacity constraints and assay-specific objectives.
- **Policy adaptation:** group-relative updates with exact block-action likelihoods, reference KL regularization, and supervised replay.
- **Comparisons:** random search, cross-entropy calibration, a conditional GAN adaptation, and an independent kinetic policy.
- **Data:** the yeast model, physiological/proteomic inputs, controlled-query mappings, and condition partitions.

## 📁 Repository layout

```text
ecGEM-RL/
├── code/                 # Models, data preparation, training, and baselines
├── data/
│   ├── ecgem/            # Yeast model and physiological/proteomic inputs
│   ├── raw/              # Fixed query mappings and systems partitions
│   ├── provenance.json   # Origins and SHA-256 checksums
│   └── README.md         # Data descriptions and molecular-data download steps
├── docs/
│   ├── workflow.md       # Training, ablations, outputs, and code reference
│   └── third_party.md    # Attribution and upstream license notice
├── requirements.txt
├── pyproject.toml        # Ruff conventions
├── CITATION.cff
└── LICENSE
```

## ⚙️ Installation

The workflow targets **Python 3.11+ on Linux**, a **CUDA GPU with bfloat16 support**, and **Gurobi with a valid license**. MMseqs2 is required for molecular sequence clustering.

```bash
git clone https://github.com/ZouJoelin/ecGEM-RL.git
cd ecGEM-RL

conda create -n ecgem-rl python=3.11
conda activate ecgem-rl
pip install -r requirements.txt
conda install -c conda-forge -c bioconda mmseqs2
```

Use a CUDA-enabled PyTorch build compatible with your GPU driver. Configure your Gurobi license before running metabolic optimization.

## 🚀 Getting started

First, follow the [molecular input download steps](data/README.md#molecular-inputs) to obtain the DLKcat measurements and yeast sequence export. Then run the following commands from the repository root:

```bash
# Prepare metabolic and molecular inputs
python code/ecgem.py
python code/prepare_queries.py
python code/extract_features.py
python code/prepare_systems.py

# Pretrain one molecular predictor
python code/train_molecular.py --seeds 42

# Adapt it using systems feedback
python code/train_grpo.py --fold 0 --seed 42 --updates 100 --variant full
```

Feature extraction downloads the pretrained ESM-2 weights on first use. Training outputs are written to `outputs/experiments/`; preparation metadata goes to `outputs/metadata/`. Generated features, caches, and run outputs are ignored by Git.

See the [workflow guide](docs/workflow.md) for the other folds, ablations, comparison methods, and output definitions.

## 🔬 Learning workflow

1. **Encode molecular queries.** Concatenate 320-dimensional ESM-2 features and 2,048-bit Morgan fingerprints.
2. **Learn a molecular prior.** Fit the shared Gaussian predictor using kinetic measurements.
3. **Sample kinetic candidates.** Explore blocks of up to 32 queries, with eight candidates per group.
4. **Evaluate cellular consequences.** Solve the ecGEM and score growth, exchange fluxes, and enzyme allocation.
5. **Update with molecular anchoring.** Optimize the group-relative objective with reference KL and supervised replay.
6. **Select on validation conditions.** Retain a policy subject to molecular validation-error tolerance before evaluating held-out conditions.

The bundled systems tables contain 50 controlled molecular queries, 92 reaction mappings, eight growth assays, and nine chemostat conditions. See [data documentation](data/README.md) for units and provenance.

## 📚 Citation

If you use this implementation, please cite the software:

```bibtex
@software{zou_ecgem_rl_2026,
  author = {Zou, Jialin},
  title = {{ecGEM-RL}: Molecular-to-Systems Learning for Enzyme Kinetic Prediction},
  year = {2026},
  url = {https://github.com/ZouJoelin/ecGEM-RL}
}
```

Machine-readable citation information is available in [CITATION.cff](CITATION.cff).

## 🤝 Acknowledgements and license

This work builds on [EnzymeTuning](https://github.com/hongzhonglu/EnzymeTuning), [DLKcat](https://github.com/SysBioChalmers/DLKcat), [ESM](https://github.com/facebookresearch/esm), [UniProt](https://www.uniprot.org/), [COBRApy](https://github.com/opencobra/cobrapy), and [RDKit](https://github.com/rdkit/rdkit).

ecGEM-RL is released under the [MIT License](LICENSE). Attribution and the license notice for the bundled EnzymeTuning inputs and adapted cGAN architecture are retained in [third-party notices](docs/third_party.md). External datasets and pretrained weights retain their upstream terms.

For questions or bug reports, please [open an issue](https://github.com/ZouJoelin/ecGEM-RL/issues).
