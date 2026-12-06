"""An enzyme-capacity model with explicit chemostat input/target contracts."""

import hashlib
import json
from pathlib import Path

import cobra
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sympy import Add


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/ecgem"
ESSENTIALS = ("r_1654", "r_2100", "r_1861", "r_1992", "r_2005", "r_2060", "r_1832",
              "r_4593", "r_4595", "r_4596", "r_4597", "r_2049", "r_4594", "r_4600", "r_2020")
EXCHANGES = {"glucose": "r_1714", "ethanol": "r_1761", "co2": "r_1672", "oxygen": "r_1992"}


def cell_string(value):
    while isinstance(value, np.ndarray):
        if not value.size:
            return ""
        if value.size != 1:
            raise ValueError(f"Non-scalar MATLAB cell: {value.shape}")
        value = value.flat[0]
    return str(value)


def configure(model):
    model.solver.configuration.verbosity = 0
    model.solver.problem.Params.Threads = 1
    model.tolerance = 1e-9
    model._m2s_solver_calls = 0
    model._m2s_tiebreak_expression = None
    return model


def optimize(model):
    model._m2s_solver_calls += 1
    return model.optimize(raise_error=True)


def build_base_model():
    cobra.Configuration().solver = "gurobi"
    source = SOURCE / "Saccharomyces_cerevisiae_dl.mat"
    bundle = loadmat(source)
    raw = bundle["model"][0, 0]
    enzyme = bundle["enzymedata_DL_org"][0, 0]
    model = configure(cobra.io.load_matlab_model(str(source), variable_name="model"))
    matrix = raw["S"]
    exchange_mask = (np.asarray((matrix > 0).sum(axis=0)).ravel() == 0)
    exchange_mask |= (np.asarray((matrix < 0).sum(axis=0)).ravel() == 0)
    exchange_ids = [cell_string(rid) for rid, selected in zip(raw["rxns"], exchange_mask) if selected]
    pool = cobra.Metabolite("m2s_protein_pool", compartment="c")
    proteins = {}
    draws = []
    for gene_cell, weight in zip(enzyme["proteins"], enzyme["proteinMW"].ravel()):
        gene = cell_string(gene_cell)
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError(f"Invalid protein mass: {gene}")
        metabolite = cobra.Metabolite("m2s_protein_" + gene, compartment="c")
        proteins[gene] = metabolite
        draw = cobra.Reaction("m2s_draw_" + gene)
        draw.bounds = (0, 1000)
        draw.add_metabolites({pool: -float(weight), metabolite: 1})
        draws.append(draw)
    supply = cobra.Reaction("m2s_pool_exchange")
    supply.bounds = (0, 230)
    supply.add_metabolites({pool: 1})
    model.add_reactions([*draws, supply])
    rows = []
    for index, reaction_cell in enumerate(enzyme["rxn_list"]):
        reaction = model.reactions.get_by_id(cell_string(reaction_cell))
        subunits = [(cell_string(gene), float(coefficient))
                    for gene, coefficient in zip(enzyme["subunit"][index],
                                                 enzyme["subunit_stoichiometry"][index])
                    if np.asarray(gene).size]
        if {gene for gene, _ in subunits} != {gene.id for gene in reaction.genes}:
            raise ValueError(f"GPR/subunit mismatch: {reaction.id}")
        kcat = float(enzyme["kcat"][index, 0])
        if not np.isfinite(kcat) or kcat <= 0:
            raise ValueError(f"Invalid prior turnover: {reaction.id}")
        for gene, coefficient in subunits:
            if coefficient <= 0:
                raise ValueError(f"Invalid subunit stoichiometry: {reaction.id}")
            reaction.add_metabolites({proteins[gene]: -coefficient / kcat})
            rows.append({"enzyme_row": index, "reaction_id": reaction.id, "gene": gene,
                         "subunit_stoichiometry": coefficient, "kcat_original_per_hour": kcat,
                         "substrate": cell_string(enzyme["substrate"][index])})
    model.objective = model.reactions.r_2111
    model.objective_direction = "max"
    destination = ROOT / "data/raw"
    destination.mkdir(parents=True, exist_ok=True)
    cobra.io.save_json_model(model, str(destination / "ecgem_base.json"))
    pd.DataFrame(rows).to_csv(destination / "ecgem_enzyme_coefficients.csv", index=False)
    metadata = {"source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "prior": "enzymedata_DL_org", "original_vs_other_prior_differences": int(np.count_nonzero(enzyme["kcat"] != bundle["enzymedata"][0, 0]["kcat"])),
                "exchange_ids": exchange_ids, "enzyme_rows": len(enzyme["rxn_list"]),
                "enzyme_coefficients": len(rows), "proteins": len(proteins),
                "pool_unit": "mg/gDW", "enzyme_unit": "mmol/gDW", "kinetic_unit": "h^-1",
                "original_bounds_preserved": True}
    (destination / "ecgem_base_metadata.json").write_text(json.dumps(metadata, indent=2))
    return model, metadata


def minimal_medium(model, exchange_ids):
    for reaction_id in exchange_ids:
        model.reactions.get_by_id(reaction_id).lower_bound = 0
    for reaction_id in (*ESSENTIALS, "r_1714"):
        model.reactions.get_by_id(reaction_id).lower_bound = -1000
    for reaction_id in ("r_1663", "r_4062", "r_4064", "r_1631", "r_1634"):
        model.reactions.get_by_id(reaction_id).upper_bound = 0
    model.reactions.r_2111.upper_bound = 1000


def solve_chemostat(model, exchange_ids, condition, conditional_proteome=False, reported_reactions=()):
    dilution, _, ethanol, co2, oxygen, protein, _ = np.asarray(condition, dtype=float)
    calls = 0
    with model:
        minimal_medium(model, exchange_ids)
        model.reactions.r_2111.bounds = (dilution, dilution)
        model.reactions.m2s_pool_exchange.upper_bound = protein * 1000
        if conditional_proteome:
            model.reactions.r_1761.upper_bound = ethanol
            model.reactions.r_1672.upper_bound = co2
            model.reactions.r_1992.lower_bound = -oxygen
        model.objective = model.reactions.r_1714
        model.objective_direction = "max"
        first = optimize(model)
        calls += 1
        model.reactions.r_1714.lower_bound = first.objective_value - max(1e-7, abs(first.objective_value) * 1e-5)
        model.objective = model.reactions.m2s_pool_exchange
        model.objective_direction = "min"
        second = optimize(model)
        calls += 1
        model.reactions.m2s_pool_exchange.upper_bound = min(protein * 1000, second.objective_value + max(1e-5, abs(second.objective_value) * 1e-5))
        draws = [reaction for reaction in model.reactions if reaction.id.startswith("m2s_draw_")]
        if model._m2s_tiebreak_expression is None:
            terms = [(reaction.flux_expression / 1e-4) ** 2 for reaction in draws]
            terms += [(model.reactions.get_by_id(rid).flux_expression / 10) ** 2 for rid in EXCHANGES.values()]
            model._m2s_tiebreak_expression = Add(*terms)
        model.objective = model.problem.Objective(model._m2s_tiebreak_expression, direction="min")
        solution = optimize(model)
        calls += 1
        if solution.status != "optimal":
            raise RuntimeError(f"Unexpected solver status: {solution.status}")
        return {"status": solution.status, "solver_calls": calls,
                "input_dilution": dilution, "growth_is_prediction": False,
                "conditional_proteome": conditional_proteome,
                "fluxes": {name: float(solution.fluxes[rid]) * (-1 if name in ("glucose", "oxygen") else 1) for name, rid in EXCHANGES.items()},
                "protein": {reaction.id.removeprefix("m2s_draw_"): float(solution.fluxes[reaction.id]) for reaction in draws},
                "reported_reactions": {rid: float(solution.fluxes[rid]) for rid in reported_reactions},
                "pool_mg_per_gdw": float(solution.fluxes["m2s_pool_exchange"]),
                "mass_balance_max_abs": max(abs(metabolite.constraint.primal) for metabolite in model.metabolites)}


def load_base_model():
    cobra.Configuration().solver = "gurobi"
    model = configure(cobra.io.load_json_model(str(ROOT / "data/raw/ecgem_base.json")))
    metadata = json.loads((ROOT / "data/raw/ecgem_base_metadata.json").read_text())
    return model, metadata


class InvalidKineticAction(ValueError):
    pass


def apply_kinetics(model, mapping, log10_values):
    values = np.asarray(log10_values, dtype=float)
    if not np.isfinite(values).all() or np.any(np.abs(values) > 12):
        raise InvalidKineticAction("Kinetics outside the declared numerical range [1e-12,1e12]/s")
    for row in mapping.itertuples():
        coefficient = -row.subunit_stoichiometry / (3600 * 10 ** values[row.query_index])
        reaction = model.reactions.get_by_id(row.reaction_id)
        metabolite = model.metabolites.get_by_id("m2s_protein_" + row.gene)
        reaction.add_metabolites({metabolite: coefficient}, combine=False)


def load_growth_assays(model, exchange_ids):
    rows = loadmat(SOURCE / "Saccharomyces_cerevisiae_dl.mat")["max_growth"]
    result = []
    for index, row in enumerate(rows):
        carbon = cell_string(row[1])
        if (cell_string(row[13]), cell_string(row[14]), cell_string(row[15])) != ("aerobic", "Batch", "MIN"):
            raise ValueError(f"An unimplemented maximum-growth context: {index}")
        matches = [rid for rid in exchange_ids
                   if model.reactions.get_by_id(rid).name.casefold() == (carbon + " exchange").casefold()]
        if len(matches) != 1:
            raise ValueError(f"Ambiguous carbon exchange: {carbon}")
        result.append({"assay_id": index, "carbon": carbon, "exchange_id": matches[0],
                       "observed_growth": float(np.asarray(row[2]).item()),
                       "oxygen": "aerobic", "medium": "MIN", "assay": "Batch"})
    return pd.DataFrame(result)


def solve_max_growth(model, exchange_ids, assay):
    with model:
        minimal_medium(model, exchange_ids)
        model.reactions.r_1714.lower_bound = 0
        model.reactions.get_by_id(assay["exchange_id"]).lower_bound = -1000
        model.reactions.m2s_pool_exchange.upper_bound = 230
        model.objective = model.reactions.r_2111
        model.objective_direction = "max"
        solution = optimize(model)
        return {"status": solution.status, "growth": float(solution.fluxes["r_2111"]),
                "growth_is_prediction": True, "solver_calls": 1,
                "protein_pool_prior_mg_per_gdw": 230}


def main():
    (ROOT / "outputs/metadata").mkdir(parents=True, exist_ok=True)
    model, metadata = build_base_model()
    condition = pd.read_excel(SOURCE / "growthdata.xlsx").iloc[7].to_numpy(dtype=float)
    result = solve_chemostat(model, metadata["exchange_ids"], condition)
    (ROOT / "outputs/metadata/ecgem_first_solve.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "protein"}, indent=2), flush=True)
    print(f"Reported {len(result['protein'])} enzyme demands", flush=True)


if __name__ == "__main__":
    main()
