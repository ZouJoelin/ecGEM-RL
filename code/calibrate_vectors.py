"""Budget-matched vector calibration on the same native ecGEM controlled subset."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import torch

from conditional_gan import fit_and_sample
from molecular import MolecularPolicy
from system_feedback import SystemFeedback


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(3), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--method", choices=["random", "cem", "cgan"], required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(args.seed + args.fold * 1000)
    reference_path = ROOT / f"outputs/experiments/grpo/fold_{args.fold}/seed_{args.seed}/full/metrics.json"
    reference = json.loads(reference_path.read_text())
    budget = reference["total_solver_calls"] - sum(row["solver_calls"] for row in reference["systems_test"].values())
    destination = ROOT / f"outputs/experiments/calibration/{args.method}/fold_{args.fold}/seed_{args.seed}"
    destination.mkdir(parents=True, exist_ok=False)
    snapshot = destination / "code_snapshot"
    snapshot.mkdir()
    hashes = {}
    for name in ("calibrate_vectors.py", "conditional_gan.py", "system_feedback.py", "ecgem.py", "molecular.py"):
        source = ROOT / "code" / name
        shutil.copy2(source, snapshot / name)
        hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    (destination / "run_metadata.json").write_text(json.dumps(
        {"arguments": vars(args), "source_sha256": hashes, "budget_source": str(reference_path),
         "LP_QP_budget_training_and_selection": budget}, indent=2))
    feedback = SystemFeedback(args.fold)
    order = pd.read_csv(ROOT / "data/features/query_order.csv")
    indices = pd.Index(order.query_id).get_indexer(feedback.queries.query_id)
    features = torch.as_tensor(np.load(ROOT / "data/features/molecular_features.npy")[indices], device="cuda")
    model = MolecularPolicy().cuda().eval()
    model.load_state_dict(torch.load(ROOT / f"outputs/experiments/molecular_supervised/seed_{args.seed}/checkpoint.pt", weights_only=True)["state_dict"])
    with torch.inference_mode():
        mean, scale = model(features)
    center, sigma = mean.cpu().numpy().astype(float), scale.cpu().numpy().astype(float)
    train_cost = 6 * len(feedback.fold["chemostat"]["train"]) + len(feedback.fold["growth"]["train"])
    validation_cost = 6 * len(feedback.fold["chemostat"]["validation"]) + len(feedback.fold["growth"]["validation"])
    best_values = center.copy()
    initial_validation, _ = feedback.evaluate(best_values, "validation")
    best_validation = initial_validation["reward"]
    selected_candidate = "supervised_center"
    trace, validation_trace = [], [{"round": 0, "cumulative_solver_calls": feedback.model._m2s_solver_calls,
                                  "training_candidates": 0, **initial_validation}]
    start = time.monotonic()

    def full_score(values, phase):
        before = feedback.model._m2s_solver_calls
        _, predictions = feedback.evaluate(values, "train")
        score = 0.5 * np.mean([row["reward"] for row in predictions["chemostat"]])
        score += 0.5 * np.mean([row["reward"] for row in predictions["growth"]])
        row = {"candidate": len(trace), "phase": phase, "training_reward": float(score),
               "solver_calls": feedback.model._m2s_solver_calls - before,
               "cumulative_solver_calls": feedback.model._m2s_solver_calls,
               "elapsed_seconds": time.monotonic() - start}
        trace.append(row)
        with (destination / "training_trace.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        return float(score)

    def consider(values, round_id):
        nonlocal best_validation, best_values, selected_candidate
        if feedback.model._m2s_solver_calls + validation_cost > budget:
            return
        validation, _ = feedback.evaluate(values, "validation")
        validation_trace.append({"round": round_id, "cumulative_solver_calls": feedback.model._m2s_solver_calls,
                                 "training_candidates": len(trace), **validation})
        if validation["reward"] > best_validation:
            best_validation = validation["reward"]
            best_values = values.copy()
            selected_candidate = round_id
        pd.DataFrame(validation_trace).to_csv(destination / "validation_trace.csv", index=False)
        np.save(destination / "selected_log10_kcat.npy", best_values)
        print(f"{args.method} fold={args.fold} seed={args.seed} round={round_id} candidates={len(trace)} validation={validation['reward']:.5f} calls={feedback.model._m2s_solver_calls}/{budget}", flush=True)

    population, scores, round_id = [], [], 0
    abc_best = None
    while feedback.model._m2s_solver_calls + train_cost + validation_cost <= budget:
        round_id += 1
        if args.method == "cgan" and round_id > 1:
            ranking = np.argsort(scores)[::-1][:64]
            retained = np.asarray(population)[ranking]
            retained_scores = np.asarray(scores)[ranking]
            if np.ptp(retained_scores) <= 1e-10:
                (destination / "constant_score_population.json").write_text(json.dumps(
                    {"round": round_id, "status": "no_conditional_training_signal"}, indent=2))
                break
            samples, generator, metadata, history = fit_and_sample(retained, retained_scores, 32,
                                                                  args.seed + round_id)
            torch.save({"state_dict": {key: value.detach().cpu() for key, value in generator.state_dict().items()}, "metadata": metadata}, destination / f"generator_round_{round_id}.pt")
            pd.DataFrame(history).to_csv(destination / f"gan_history_round_{round_id}.csv", index=False)
        else:
            count = 96 if args.method == "cgan" else 8
            samples = rng.normal(center, sigma, size=(count, len(center)))
        batch_values, batch_scores = [], []
        for values in samples:
            if feedback.model._m2s_solver_calls + train_cost + validation_cost > budget:
                break
            score = full_score(values, "abc_initialization" if args.method == "cgan" and round_id == 1 else args.method)
            batch_values.append(values.copy())
            batch_scores.append(score)
            population.append(values.copy())
            scores.append(score)
        if not batch_scores:
            break
        winner = int(np.argmax(scores))
        consider(population[winner], round_id)
        if args.method == "cgan" and round_id == 1:
            abc_best = {"log10_kcat": best_values.tolist(),
                        "best_proposal_training_reward": scores[winner],
                        "selected_validation_reward": best_validation,
                        "solver_calls": feedback.model._m2s_solver_calls,
                        "proposal_count": len(trace), "note": "ABC/rejection initialization; smaller budget than the complete cGAN run"}
        if args.method == "cem":
            elite = np.argsort(batch_scores)[::-1][:max(2, len(batch_scores) // 4)]
            values = np.asarray(batch_values)[elite]
            center = 0.5 * center + 0.5 * values.mean(axis=0)
            sigma = np.maximum(0.05, 0.5 * sigma + 0.5 * values.std(axis=0))
        if args.method == "cgan" and round_id >= 4:
            break
    used_before_test = feedback.model._m2s_solver_calls
    summary, predictions = feedback.evaluate(best_values, "test")
    (destination / "system_predictions.json").write_text(json.dumps(predictions, indent=2))
    np.save(destination / "selected_log10_kcat.npy", best_values)
    if abc_best is not None:
        abc_summary, abc_predictions = feedback.evaluate(np.array(abc_best["log10_kcat"]), "test")
        abc_best["systems_test"] = abc_summary
        (destination / "abc_initialization_predictions.json").write_text(json.dumps(abc_predictions, indent=2))
    result = {"data_kind": "ACTUAL_CONTROLLED_COVERAGE_CALIBRATION", "method": args.method,
              "fold": args.fold, "seed": args.seed, "controlled_queries": len(center),
              "rounds": round_id, "training_candidates": len(trace), "budget_LP_QP": budget,
              "used_LP_QP_before_test": used_before_test, "total_solver_calls": feedback.model._m2s_solver_calls,
              "budget_fraction": used_before_test / budget, "selected_candidate": selected_candidate,
              "initial_validation_reward": initial_validation["reward"], "best_validation_reward": best_validation,
              "systems_test": summary, "seconds": time.monotonic() - start,
              "ABC_initialization": abc_best,
              "interpretation": "Vector calibration initialized from the same supervised Gaussian prior; general molecular predictor remains frozen",
              "cGAN_adaptation": "Published architecture, global min/max scaling, median labels, 500 epochs, top-64 retention; condition +1 selects high reward; controlled coverage and budget differ from original publication" if args.method == "cgan" else None}
    (destination / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
