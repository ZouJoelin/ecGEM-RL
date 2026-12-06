"""Fixed-mask system rewards and complete-cohort metrics for continuous policies."""

import json
from pathlib import Path

from cobra.exceptions import OptimizationError
import numpy as np
import pandas as pd

from ecgem import (SOURCE, InvalidKineticAction, apply_kinetics, load_base_model,
                   solve_chemostat, solve_max_growth)


ROOT = Path(__file__).resolve().parents[1]
CONDITION_COLUMNS = ["dilution", "glucose", "ethanol", "co2", "oxygen", "protein", "ammonium"]
FLUX_NAMES = ["glucose", "ethanol", "co2", "oxygen"]


class SystemFeedback:
    def __init__(self, fold):
        self.model, metadata = load_base_model()
        self.exchange_ids = metadata["exchange_ids"]
        self.mapping = pd.read_csv(ROOT / "data/raw/controlled_enzyme_reactions.csv")
        self.queries = pd.read_csv(ROOT / "data/raw/controlled_queries.csv").sort_values("query_index")
        self.conditions = pd.read_csv(ROOT / "data/raw/chemostat_conditions.csv").set_index("condition_id")
        self.growth = pd.read_csv(ROOT / "data/raw/growth_assays.csv").set_index("assay_id")
        self.fold = json.loads((ROOT / "data/raw/system_partitions.json").read_text())[fold]
        self.proteome = pd.read_csv(SOURCE / "Clim_all.csv").drop_duplicates().set_index("all_gene")
        if not self.proteome.index.is_unique:
            raise ValueError("Ambiguous measured protein identifiers")
        self.genes = [reaction.id.removeprefix("m2s_draw_") for reaction in self.model.reactions
                      if reaction.id.startswith("m2s_draw_")]
        self.growth_scale = max(0.01, float(self.growth.loc[self.fold["growth"]["train"], "observed_growth"].std(ddof=0)))
        self.flux_scales = self.conditions.loc[self.fold["chemostat"]["train"], FLUX_NAMES].std(ddof=0).clip(lower=0.1).to_numpy()
        self.protein_floor = 1e-12

    def chemostat(self, condition_id):
        condition = self.conditions.loc[condition_id]
        calls_before = self.model._m2s_solver_calls
        try:
            blind = solve_chemostat(self.model, self.exchange_ids, condition[CONDITION_COLUMNS])
            conditional = solve_chemostat(self.model, self.exchange_ids, condition[CONDITION_COLUMNS], True)
        except OptimizationError as error:
            return {"status": "infeasible", "reward": -101.0, "error": str(error),
                    "condition_id": condition_id, "solver_calls": self.model._m2s_solver_calls - calls_before}
        observed_flux = condition[FLUX_NAMES].to_numpy(dtype=float)
        predicted_flux = np.array([blind["fluxes"][name] for name in FLUX_NAMES])
        observed_protein = self.proteome[f"prot.{condition_id + 1}"].reindex(self.genes).to_numpy(dtype=float)
        mask = np.isfinite(observed_protein) & (observed_protein > 0)
        predicted_protein = np.array([conditional["protein"][gene] for gene in self.genes])
        if np.any(predicted_protein < -1e-8):
            raise FloatingPointError("Negative enzyme use beyond solver tolerance")
        predicted_protein = np.maximum(predicted_protein, 0)
        actual, prediction = observed_protein[mask], predicted_protein[mask]
        if len(actual) < 3:
            raise ValueError("Fewer than three fixed-mask proteome targets")
        log_actual = np.log10(actual + self.protein_floor)
        log_prediction = np.log10(prediction + self.protein_floor)
        ratio = prediction / actual
        flux_loss = float(np.mean(np.abs(predicted_flux - observed_flux) / self.flux_scales))
        protein_loss = float(np.median(np.abs(log_prediction - log_actual)))
        extreme = float(np.mean((ratio < 0.01) | (ratio > 100) | (prediction == 0)))
        loss = (0.5 * flux_loss + 0.3 * protein_loss + 0.1 * extreme) / 0.9
        correlation = float(np.corrcoef(log_actual, log_prediction)[0, 1])
        if not np.isfinite(correlation):
            raise FloatingPointError("Undefined fixed-mask protein correlation")
        return {"status": "optimal", "condition_id": condition_id, "reward": -min(loss, 100),
                "flux_loss": flux_loss, "protein_loss": protein_loss, "extreme_fraction": extreme,
                "proteome_pcc": correlation, "protein_targets": int(mask.sum()),
                "observed_flux": observed_flux.tolist(), "predicted_flux": predicted_flux.tolist(),
                "protein_genes": list(np.array(self.genes)[mask]), "observed_protein": actual.tolist(),
                "predicted_protein": prediction.tolist(), "solver_calls": self.model._m2s_solver_calls - calls_before,
                "mass_balance_max_abs": max(blind["mass_balance_max_abs"], conditional["mass_balance_max_abs"])}

    def growth_assay(self, assay_id):
        assay = self.growth.loc[assay_id]
        calls_before = self.model._m2s_solver_calls
        try:
            result = solve_max_growth(self.model, self.exchange_ids, assay)
        except OptimizationError as error:
            return {"status": "infeasible", "reward": -101.0, "assay_id": assay_id,
                    "error": str(error), "solver_calls": self.model._m2s_solver_calls - calls_before}
        observed = float(assay.observed_growth)
        loss = abs(result["growth"] - observed) / self.growth_scale
        return {"status": "optimal", "assay_id": assay_id, "carbon": assay.carbon,
                "observed_growth": observed, "predicted_growth": result["growth"],
                "growth_loss": loss, "reward": -min(loss, 100),
                "solver_calls": self.model._m2s_solver_calls - calls_before}

    def reward(self, values, condition_id, assay_id):
        with self.model:
            try:
                apply_kinetics(self.model, self.mapping, values)
            except InvalidKineticAction as error:
                return -101.0, {"invalid_action": str(error), "solver_calls": 0}
            chemo = self.chemostat(condition_id)
            growth = self.growth_assay(assay_id)
        detail = {"chemostat_status": chemo["status"], "growth_status": growth["status"],
                  "chemostat_reward": chemo["reward"], "growth_reward": growth["reward"],
                  "condition_id": condition_id, "assay_id": assay_id,
                  "solver_calls": chemo["solver_calls"] + growth["solver_calls"]}
        return 0.5 * (chemo["reward"] + growth["reward"]), detail

    def evaluate(self, values, split):
        with self.model:
            if values is not None:
                apply_kinetics(self.model, self.mapping, values)
            chemo = [self.chemostat(int(index)) for index in self.fold["chemostat"][split]]
            growth = [self.growth_assay(int(index)) for index in self.fold["growth"][split]]
        valid_c = [row for row in chemo if row["status"] == "optimal"]
        valid_g = [row for row in growth if row["status"] == "optimal"]
        flux_rmse = float(np.sqrt(np.mean([(np.array(row["predicted_flux"]) - row["observed_flux"]) ** 2 for row in valid_c]))) if valid_c else None
        growth_rmse = float(np.sqrt(np.mean([(row["predicted_growth"] - row["observed_growth"]) ** 2 for row in valid_g]))) if valid_g else None
        summary = {"split": split, "fold": self.fold["fold"], "growth_rmse": growth_rmse if len(valid_g) == len(growth) else None,
                   "flux_rmse": flux_rmse if len(valid_c) == len(chemo) else None,
                   "proteome_pcc": float(np.mean([row["proteome_pcc"] for row in valid_c])) if len(valid_c) == len(chemo) else None,
                   "extreme_fraction": float(np.mean([row["extreme_fraction"] for row in valid_c])) if len(valid_c) == len(chemo) else None,
                   "chemostat_feasible": len(valid_c), "chemostat_total": len(chemo),
                   "growth_feasible": len(valid_g), "growth_total": len(growth),
                   "feasible_only_flux_rmse": flux_rmse, "feasible_only_growth_rmse": growth_rmse,
                   "reward": float(np.mean([row["reward"] for row in [*chemo, *growth]])),
                   "solver_calls": sum(row["solver_calls"] for row in [*chemo, *growth]),
                   "data_kind": "ACTUAL_ECGEM_SIMULATION_AGAINST_REAL_OBSERVATIONS"}
        return summary, {"chemostat": chemo, "growth": growth}
