# 🚀 Workflow guide

Run commands from the repository root after installing dependencies, configuring Gurobi, and downloading the [molecular inputs](../data/README.md#molecular-inputs).

## Prepare inputs

```bash
python code/ecgem.py
python code/prepare_queries.py
python code/extract_features.py
python code/prepare_systems.py
```

The first command builds the enzyme-capacity model from the bundled yeast reconstruction. Query preparation uses MMseqs2 to create molecular partitions. Feature extraction uses a frozen `esm2_t6_8M_UR50D` encoder and radius-two, 2,048-bit Morgan fingerprints. Systems preparation selects the controlled query subset and writes the condition partitions and metadata consumed by training.

## Pretrain the molecular predictor

```bash
python code/train_molecular.py --seeds 42 123 3407
```

The predictor has hidden widths 512, 256, and 128, with separate Gaussian mean and scale heads. Pretraining minimizes Gaussian negative log-likelihood and selects checkpoints using molecular validation loss.

Checkpoints and prediction tables are written to:

```text
outputs/experiments/molecular_supervised/seed_<seed>/
```

## Adapt with physiological feedback

```bash
python code/train_grpo.py --fold 0 --seed 42 --updates 100 --variant full
```

`--fold` accepts `0`, `1`, or `2`. Use a seed for which molecular pretraining has produced a checkpoint. Each update samples eight candidates on a block of up to 32 queries; coordinates outside the block remain at the policy median. Reference KL and supervised replay constrain molecular drift.

Available variants:

| Variant | Change |
| --- | --- |
| `full` | KL anchoring, supervised replay, and proteomic feedback |
| `no_kl` | Remove the reference KL penalty |
| `no_replay` | Remove supervised molecular replay |
| `no_proteome` | Remove the proteomic terms from the chemostat reward |

For example:

```bash
python code/train_grpo.py --fold 0 --seed 42 --updates 100 --variant no_kl
```

The current implementation updates the shared output heads while keeping the pretrained trunk fixed. Full-policy validation uses a molecular RMSE retention tolerance of 0.05 log-units. Hyperparameters are defined in the training scripts and saved with each run.

## Comparison methods

After the matching `full` GRPO run, vector calibration uses its recorded solver-call budget:

```bash
python code/calibrate_vectors.py --fold 0 --seed 42 --method random
python code/calibrate_vectors.py --fold 0 --seed 42 --method cem
python code/calibrate_vectors.py --fold 0 --seed 42 --method cgan
```

`cgan` is a PyTorch adaptation of the EnzymeTuning architecture within the same controlled-query and budget interface; it is not the upstream EnzymeTuning execution pipeline.

The independent-policy control uses fold 0 and seed 42:

```bash
python code/train_independent_policy.py
```

## Outputs and evaluation

| Location | Contents |
| --- | --- |
| `outputs/metadata/` | Preparation manifests, hashes, and mapping metadata |
| `outputs/logs/` | Sequence clustering logs |
| `outputs/experiments/molecular_supervised/` | Supervised checkpoints, learning histories, and molecular predictions |
| `outputs/experiments/grpo/` | Policy checkpoints, reward traces, validation selections, and test predictions |
| `outputs/experiments/calibration/` | Budget-matched vector calibration outputs |
| `outputs/experiments/independent_policy/` | Independent Gaussian policy control |

Molecular summaries report log-RMSE, log-MAE, Pearson correlation, coefficient of determination, and Gaussian interval coverage. Systems summaries report growth and exchange-flux errors, fixed-mask proteome correlation, extreme allocation discrepancies, feasibility, and solver calls.

The GRPO outputs distinguish the original ecGEM (`B0`), supervised molecular parameterization (`B1`), and adapted molecular policy (`B2`). Chemostat dilution is an input; predicted exchange fluxes and conditional proteome demands are scored according to the assay definition. Batch growth is evaluated as a separate prediction task.

Training directories are created once per fold/seed/variant. Existing run directories cause an error rather than being overwritten.

## Code reference

| Module | Responsibility |
| --- | --- |
| `molecular.py` | Gaussian MLP, negative log-likelihood, and analytic KL |
| `ecgem.py` | Enzyme-capacity model construction and LP/QP simulation |
| `system_feedback.py` | Assay-specific rewards, masks, and systems metrics |
| `prepare_queries.py` | Molecular cleaning, query mapping, and sequence splits |
| `extract_features.py` | Frozen protein embeddings and substrate fingerprints |
| `prepare_systems.py` | Controlled reaction mappings and condition partitions |
| `train_molecular.py` | Supervised pretraining and molecular metrics |
| `train_grpo.py` | Shared-policy adaptation and ablations |
| `calibrate_vectors.py` | Random, cross-entropy, and cGAN vector calibration |
| `conditional_gan.py` | Conditional generator/discriminator implementation |
| `train_independent_policy.py` | Independent per-query Gaussian policy control |
