"""Clean kinetic measurements, map yeast queries and freeze clustered partitions."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.io import loadmat

from ecgem import cell_string, SOURCE


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"


def query_id(sequence, smiles):
    return "q_" + hashlib.sha256((sequence + "\0" + smiles).encode()).hexdigest()[:20]


def protein_id(sequence):
    return "p_" + hashlib.sha256(sequence.encode()).hexdigest()[:20]


def main():
    executable = shutil.which("mmseqs")
    if executable is None:
        raise FileNotFoundError("Install MMseqs2 and add mmseqs to PATH before preparing queries")
    for directory in (RAW, ROOT / "outputs/metadata", ROOT / "outputs/logs"):
        directory.mkdir(parents=True, exist_ok=True)
    RDLogger.DisableLog("rdApp.error")
    source = ROOT / "data/external/DLKcat/DeeplearningApproach/Data/database/Kcat_combination_0918.json"
    entries = json.loads(source.read_text())
    rejected = Counter()
    rows = []
    structures = defaultdict(set)
    for entry in entries:
        sequence = entry["Sequence"].strip().upper()
        smiles = entry["Smiles"]
        value = float(entry["Value"])
        if not sequence or not sequence.isalpha():
            rejected["invalid_sequence"] += 1
            continue
        if "." in smiles or not np.isfinite(value) or value <= 0:
            rejected["multicomponent_or_nonpositive"] += 1
            continue
        if entry["Unit"] != "s^(-1)":
            rejected["unsupported_unit"] += 1
            continue
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            rejected["invalid_smiles"] += 1
            continue
        canonical = Chem.MolToSmiles(molecule)
        structures[entry["Substrate"].strip().casefold()].add(canonical)
        rows.append({"sequence": sequence, "smiles": canonical, "y_log10": np.log10(value)})
    molecular = pd.DataFrame(rows).groupby(["sequence", "smiles"], as_index=False).agg(
        y_log10=("y_log10", "median"), measurement_count=("y_log10", "size")
    )
    molecular["query_id"] = [query_id(row.sequence, row.smiles) for row in molecular.itertuples()]

    yeast = pd.read_csv(RAW / "yeast_uniprot_sequences.tsv", sep="\t").fillna("")
    aliases = defaultdict(set)
    for row in yeast.itertuples(index=False, name=None):
        _, genes, sequence = row
        for gene in genes.split():
            aliases[gene].add(sequence)
    enzyme = loadmat(SOURCE / "Saccharomyces_cerevisiae_dl.mat")["enzymedata_DL_org"][0, 0]
    mappings = []
    mapping_rejected = Counter()
    for index in range(len(enzyme["rxn_list"])):
        subunits = [cell_string(value) for value in enzyme["subunit"][index] if np.asarray(value).size]
        names = [name.strip() for name in cell_string(enzyme["substrate"][index]).split(";") if name.strip()]
        if len(subunits) != 1 or len(names) != 1:
            mapping_rejected["complex_or_multiple_substrates"] += 1
            continue
        gene = subunits[0]
        options = structures[names[0].casefold()]
        if len(aliases[gene]) != 1 or len(options) != 1:
            mapping_rejected["missing_or_ambiguous_sequence_or_structure"] += 1
            continue
        sequence, smiles = next(iter(aliases[gene])), next(iter(options))
        mappings.append({"enzyme_row": index, "reaction_id": cell_string(enzyme["rxn_list"][index]),
                         "gene": gene, "substrate": names[0], "sequence": sequence, "smiles": smiles,
                         "query_id": query_id(sequence, smiles),
                         "kcat_original_per_hour": float(enzyme["kcat"][index, 0]),
                         "subunit_stoichiometry": float(enzyme["subunit_stoichiometry"][index, 0]),
                         "mapping_confidence": "single_gene_single_substrate_exact_name_unique_structure"})
    mapping = pd.DataFrame(mappings)
    if mapping.query_id.nunique() < 10:
        raise ValueError(f"Only {mapping.query_id.nunique()} independent high-confidence queries")
    combined = pd.concat([molecular[["query_id", "sequence", "smiles"]], mapping[["query_id", "sequence", "smiles"]]]).drop_duplicates("query_id").reset_index(drop=True)
    combined["protein_id"] = combined.sequence.map(protein_id)
    sequences = combined[["protein_id", "sequence"]].drop_duplicates().sort_values("protein_id")
    fasta = RAW / "molecular_sequences.fasta"
    fasta.write_text("".join(f">{row.protein_id}\n{row.sequence}\n" for row in sequences.itertuples()))
    cluster_file = RAW / "clusters40_cluster.tsv"
    command = [executable, "easy-cluster", str(fasta),
               str(RAW / "clusters40"), str(ROOT / ".cache/mmseqs"),
               "--min-seq-id", "0.4", "-c", "0.8", "--cov-mode", "0",
               "--cluster-mode", "0", "--threads", "8", "-v", "1"]
    if not cluster_file.exists():
        with (ROOT / "outputs/logs/mmseqs_cluster.log").open("w") as log:
            print("CLUSTER COMMAND", json.dumps(command), flush=True)
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    clusters = pd.read_csv(cluster_file, sep="\t", names=["cluster", "protein_id"])
    if set(clusters.protein_id) != set(sequences.protein_id):
        raise ValueError("Cluster membership does not cover the current sequence set")
    cluster_map = clusters.set_index("protein_id").cluster.to_dict()
    combined["protein_cluster"] = combined.protein_id.map(cluster_map)
    mapped_clusters = set(mapping.sequence.map(protein_id).map(cluster_map))
    eligible = sorted(set(combined.protein_cluster) - mapped_clusters)
    np.random.default_rng(1234).shuffle(eligible)
    count = max(1, round(0.15 * len(eligible)))
    assignment = {cluster: "train" for cluster in set(combined.protein_cluster)}
    assignment.update({cluster: "test" for cluster in eligible[:count]})
    assignment.update({cluster: "validation" for cluster in eligible[count:2 * count]})
    combined["split"] = combined.protein_cluster.map(assignment)
    molecular = molecular.merge(combined[["query_id", "protein_id", "protein_cluster", "split"]], on="query_id", validate="one_to_one")
    molecular.to_csv(RAW / "molecular_queries.csv", index=False)
    mapping.to_csv(RAW / "enzyme_reaction_candidates.csv", index=False)
    combined.to_csv(RAW / "all_feature_queries.csv", index=False)
    version = subprocess.check_output([command[0], "version"], text=True).strip()
    metadata = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "raw_records": len(entries),
                "rejected": dict(rejected), "valid_measurements": len(rows), "unique_queries": len(molecular),
                "duplicate_rule": "median log10 turnover for exact sequence and canonical substrate",
                "protein_sequences": len(sequences), "clusters": len(assignment),
                "split_counts": molecular.split.value_counts().to_dict(), "split_seed": 1234,
                "system_query_clusters_train_only": len(mapped_clusters), "mapped_reaction_rows": len(mapping),
                "mapped_queries": int(mapping.query_id.nunique()), "mapping_rejected": dict(mapping_rejected),
                "mmseqs_version": version, "cluster_command": command,
                "feature_queries": len(combined), "data_kind": "REAL_PUBLIC_MEASUREMENTS_AND_ANNOTATIONS"}
    (ROOT / "outputs/metadata/molecular_data_manifest.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
