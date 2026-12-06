"""Exploratory free-enzyme Gaussian policy control on outer fold zero, seed 42."""

import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import torch
from torch.distributions import Normal

from molecular import MolecularPolicy, gaussian_kl
from system_feedback import SystemFeedback


ROOT = Path(__file__).resolve().parents[1]


def main():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    destination = ROOT / "outputs/experiments/independent_policy/fold_0/seed_42"
    destination.mkdir(parents=True, exist_ok=False)
    snapshot = destination / "code_snapshot"
    snapshot.mkdir()
    for name in ("train_independent_policy.py", "system_feedback.py", "ecgem.py", "molecular.py"):
        shutil.copy2(ROOT / "code" / name, snapshot / name)
    reference = json.loads((ROOT / "outputs/experiments/grpo/fold_0/seed_42/full/metrics.json").read_text())
    budget = reference["total_solver_calls"] - sum(row["solver_calls"] for row in reference["systems_test"].values())
    feedback = SystemFeedback(0)
    order = pd.read_csv(ROOT / "data/features/query_order.csv")
    indices = pd.Index(order.query_id).get_indexer(feedback.queries.query_id)
    features = torch.as_tensor(np.load(ROOT / "data/features/molecular_features.npy")[indices], device="cuda")
    model = MolecularPolicy().cuda().eval()
    model.load_state_dict(torch.load(ROOT / "outputs/experiments/molecular_supervised/seed_42/checkpoint.pt", weights_only=True)["state_dict"])
    with torch.no_grad():
        reference_mean, reference_scale = model(features)
    mean = torch.nn.Parameter(reference_mean.clone())
    raw_scale = torch.nn.Parameter(torch.logit((reference_scale - 0.05) / 0.75, eps=1e-6))
    optimizer = torch.optim.Adam([mean, raw_scale], lr=1e-3)
    initial, _ = feedback.evaluate(reference_mean.cpu().numpy(), "validation")
    best_reward, best_step = initial["reward"], 0
    best_values = reference_mean.cpu().numpy().copy()
    validation_rows = [{"update": 0, **initial}]
    effective, step, start = 0, 0, time.monotonic()
    while step < 100 and feedback.model._m2s_solver_calls + 63 <= budget:
        step += 1
        condition = int(rng.choice(feedback.fold["chemostat"]["train"]))
        growth = int(rng.choice(feedback.fold["growth"]["train"]))
        block = rng.choice(len(mean), size=min(32, len(mean)), replace=False)
        with torch.no_grad():
            old_mean = mean.detach().clone()
            old_scale = 0.05 + 0.75 * raw_scale.sigmoid()
            old = Normal(old_mean[block], old_scale[block])
            actions = old.sample((8,))
            old_log = old.log_prob(actions).sum(-1)
            vectors = old_mean.repeat(8, 1)
            vectors[:, block] = actions
        rewards = [feedback.reward(vector, condition, growth)[0] for vector in vectors.cpu().numpy()]
        values = torch.tensor(rewards, dtype=torch.float32, device="cuda")
        std = values.std(unbiased=False)
        if std.item() > 1e-8:
            advantage = ((values - values.mean()) / (std + 1e-8)).detach()
            scale = 0.05 + 0.75 * raw_scale.sigmoid()
            ratio = (Normal(mean[block], scale[block]).log_prob(actions).sum(-1) - old_log).exp()
            surrogate = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage).mean()
            loss = -surrogate + 0.02 * gaussian_kl(mean, scale, reference_mean, reference_scale)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite independent-policy objective")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([mean, raw_scale], 1.0)
            optimizer.step()
            effective += 1
        record = {"update": step, "reward_mean": float(np.mean(rewards)),
                  "reward_std": std.item(), "solver_calls": feedback.model._m2s_solver_calls,
                  "elapsed_seconds": time.monotonic() - start}
        with (destination / "training_trace.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        if step % 10 == 0 or feedback.model._m2s_solver_calls + 63 > budget or step == 100:
            validation, _ = feedback.evaluate(mean.detach().cpu().numpy(), "validation")
            validation_rows.append({"update": step, **validation})
            if validation["reward"] > best_reward:
                best_reward, best_step = validation["reward"], step
                best_values = mean.detach().cpu().numpy().copy()
            pd.DataFrame(validation_rows).to_csv(destination / "validation_trace.csv", index=False)
            print(f"Independent policy update={step} selected={best_step} calls={feedback.model._m2s_solver_calls}/{budget}", flush=True)
    used = feedback.model._m2s_solver_calls
    systems, predictions = feedback.evaluate(best_values, "test")
    np.save(destination / "selected_log10_kcat.npy", best_values)
    (destination / "system_predictions.json").write_text(json.dumps(predictions, indent=2))
    supervised = json.loads((ROOT / "outputs/experiments/molecular_supervised/seed_42/metrics.json").read_text())
    result = {"data_kind": "ACTUAL_EXPLORATORY_INDEPENDENT_POLICY_CONTROL", "fold": 0, "seed": 42,
              "updates": step, "effective_updates": effective, "selected_update": best_step,
              "budget_LP_QP": budget, "used_LP_QP_before_test": used,
              "budget_fraction": used / budget, "systems_test": systems,
              "molecular_test": {key: supervised[key] for key in ("log10_rmse", "log10_mae", "pcc", "r2")},
              "molecular_predictor_frozen": True, "seconds": time.monotonic() - start,
              "hyperparameters": {"learning_rate": 1e-3, "group_size": 8, "block_size": min(32, len(mean)),
                                  "clip": 0.2, "kl_weight": 0.02, "gradient_norm_limit": 1},
              "scope": "One fold/seed exploratory control; per-coordinate log-turnovers have independent trainable means/scales; no molecular feature sharing"}
    (destination / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
