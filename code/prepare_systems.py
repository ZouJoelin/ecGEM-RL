"""Freeze a controlled kinetic subset, verify units and define system-level folds."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ecgem import SOURCE, apply_kinetics, load_base_model, load_growth_assays, solve_chemostat


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"


def main():
    model, metadata = load_base_model()
    candidates = pd.read_csv(RAW / "enzyme_reaction_candidates.csv")
    reference = solve_chemostat(model, metadata["exchange_ids"],
                                [0.1, 0, 0, 0, 0, 0.23, 0],
                                reported_reactions=candidates.reaction_id.tolist())
    masses = {reaction.id.removeprefix("m2s_draw_"): -reaction.get_coefficient("m2s_protein_pool")
              for reaction in model.reactions if reaction.id.startswith("m2s_draw_")}
    candidates["reference_demand_mg_per_gdw"] = [abs(reference["reported_reactions"][row.reaction_id])
        * row.subunit_stoichiometry / row.kcat_original_per_hour * masses[row.gene]
        for row in candidates.itertuples()]
    ranks = candidates.groupby("query_id").reference_demand_mg_per_gdw.sum().sort_values(ascending=False, kind="stable")
    selected_ids = sorted(ranks.index[:50])
    mapping = candidates[candidates.query_id.isin(selected_ids)].copy()
    query_indices = {identifier: index for index, identifier in enumerate(selected_ids)}
    mapping["query_index"] = mapping.query_id.map(query_indices)
    checks = []
    for identifier in selected_ids[:10]:
        row = mapping[mapping.query_id.eq(identifier)].iloc[0]
        one = pd.DataFrame([row]).assign(query_index=0)
        reaction = model.reactions.get_by_id(row.reaction_id)
        metabolite_id = "m2s_protein_" + row.gene
        before = reaction.get_coefficient(metabolite_id)
        original = np.log10(row.kcat_original_per_hour / 3600)
        with model:
            apply_kinetics(model, one, [original + np.log10(2)])
            after = reaction.get_coefficient(metabolite_id)
            np.testing.assert_allclose(after, before / 2, rtol=1e-12)
        np.testing.assert_allclose(reaction.get_coefficient(metabolite_id), before, rtol=1e-12)
        checks.append({"query_id": identifier, "reaction_id": row.reaction_id,
                       "coefficient_halves": True, "restored_after_context": True})
    mapping.to_csv(RAW / "controlled_enzyme_reactions.csv", index=False)
    mapping[["query_id", "query_index", "gene", "sequence", "smiles"]].drop_duplicates("query_id").sort_values("query_index").to_csv(RAW / "controlled_queries.csv", index=False)
    conditions = pd.read_excel(SOURCE / "growthdata.xlsx").iloc[7:].reset_index(drop=True)
    conditions.columns = ["dilution", "glucose", "ethanol", "co2", "oxygen", "protein", "ammonium"]
    conditions.insert(0, "condition_id", range(len(conditions)))
    conditions.to_csv(RAW / "chemostat_conditions.csv", index=False)
    growth = load_growth_assays(model, metadata["exchange_ids"])
    growth.to_csv(RAW / "growth_assays.csv", index=False)
    rng = np.random.default_rng(2026)
    shuffled_conditions = rng.permutation(len(conditions))
    shuffled_growth = rng.permutation(len(growth))
    folds = []
    for fold in range(3):
        entry = {"fold": fold}
        for name, permutation in (("chemostat", shuffled_conditions), ("growth", shuffled_growth)):
            parts = np.array_split(permutation, 3)
            test = parts[fold].tolist()
            remaining = [int(value) for value in permutation if value not in test]
            entry[name] = {"train": remaining[1:], "validation": remaining[:1], "test": test}
        folds.append(entry)
    (RAW / "system_partitions.json").write_text(json.dumps(folds, indent=2))
    report = {"controlled_queries": len(selected_ids), "controlled_reaction_rows": len(mapping),
              "active_queries_in_reference": int((ranks.loc[selected_ids] > 1e-12).sum()),
              "selection": "top original-protein-demand queries in an artificial D=0.1/h, P=0.23 g/gDW reference; no observed target scores",
              "reference_is_experimental_result": False, "mapping_checks": checks,
              "chemostat_conditions": len(conditions), "batch_growth_assays": len(growth),
              "folds": folds, "kinetic_unit_conversion": "s^-1 times 3600 to h^-1",
              "numerical_action_range_per_second": [1e-12, 1e12]}
    (ROOT / "outputs/metadata/system_data_manifest.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != "mapping_checks"}, indent=2), flush=True)
    print("Ten kinetic coefficient and restoration checks passed.", flush=True)


if __name__ == "__main__":
    main()
