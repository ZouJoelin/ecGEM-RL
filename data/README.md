# 🗂️ Data guide

The repository includes the compact inputs needed to describe the yeast systems-learning task. Molecular assay exports, pretrained embeddings, feature arrays, and training outputs are obtained or generated separately.

## Bundled metabolic inputs

These files are provided by [EnzymeTuning](https://github.com/hongzhonglu/EnzymeTuning) and are used without modifying their contents:

| File | Contents |
| --- | --- |
| `ecgem/Saccharomyces_cerevisiae_dl.mat` | Yeast reconstruction, enzyme/subunit annotations, prior turnover numbers, and growth assays |
| `ecgem/growthdata.xlsx` | Physiological conditions and exchange/protein measurements |
| `ecgem/Clim_all.csv` | Gene-indexed proteome observations |

The original EnzymeTuning copyright and MIT notice are retained in [third-party notices](../docs/third_party.md).

## Fixed systems tables

| File | Role |
| --- | --- |
| `raw/controlled_queries.csv` | 50 unique protein–substrate queries, with stable identifiers and query indices |
| `raw/controlled_enzyme_reactions.csv` | 92 reaction mappings, including gene, catalytic prior, and subunit stoichiometry |
| `raw/chemostat_conditions.csv` | Nine conditions, with supplied dilution and measured physiological quantities |
| `raw/growth_assays.csv` | Eight growth assays and carbon-source assignments |
| `raw/system_partitions.json` | Three fixed training/validation/test partitions for the systems tasks |

Turnover predictions use `s^-1` and are converted to `h^-1` before insertion into the metabolic model. Growth uses `h^-1`; exchange fluxes use `mmol gDW^-1 h^-1`. The model protein pool uses `mg gDW^-1`, and enzyme allocations use `mmol gDW^-1`.

These tables combine EnzymeTuning physiological inputs with ecGEM-RL mappings prepared from DLKcat substrate annotations and UniProt yeast sequences. SHA-256 checksums and upstream paths for the bundled files are recorded in [provenance.json](provenance.json).

## Molecular inputs

Run the following from the repository root to obtain the two external molecular inputs:

```bash
mkdir -p data/external/DLKcat/DeeplearningApproach/Data/database data/raw

curl --fail --location \
  'https://raw.githubusercontent.com/SysBioChalmers/DLKcat/master/DeeplearningApproach/Data/database/Kcat_combination_0918.json' \
  --output data/external/DLKcat/DeeplearningApproach/Data/database/Kcat_combination_0918.json

curl --fail --location \
  'https://rest.uniprot.org/uniprotkb/stream?format=tsv&fields=accession%2Cgene_names%2Csequence&query=%28proteome%3AUP000002311%29' \
  --output data/raw/yeast_uniprot_sequences.tsv
```

The upstream exports remain subject to their own terms. Retain the downloaded inputs when recording an experiment, since upstream datasets can change.

`code/prepare_queries.py` canonicalizes substrates, summarizes repeated measurements in log space, maps unambiguous yeast queries, and creates sequence-clustered molecular partitions. It expects an `mmseqs` executable on `PATH` and uses 40% sequence identity with 80% coverage. Queries participating in systems feedback are assigned to the molecular training partition.

`code/extract_features.py` creates the frozen ESM-2/Morgan feature arrays. `code/prepare_systems.py` regenerates the controlled-query tables and systems partitions from the selected inputs.

## Generated data

- `raw/molecular_queries.csv`: deduplicated kinetic measurements and molecular split assignments.
- `raw/all_feature_queries.csv`: the combined molecular and controlled query set.
- `raw/ecgem_base.json`: the enzyme-constrained model built from the bundled MATLAB input.
- `features/molecular_features.npy`: 2,368 features per query.
- `features/query_order.csv`: query identifiers in feature-array order.

Generated data, external downloads, model weights, and run outputs are excluded from Git. See the [workflow guide](../docs/workflow.md) for command order.
