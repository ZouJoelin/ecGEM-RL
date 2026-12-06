"""Post-train the shared molecular MLP using exact Gaussian block-action ratios."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import torch
from torch.distributions import Normal

from molecular import MolecularPolicy, gaussian_kl, gaussian_nll
from system_feedback import SystemFeedback
from train_molecular import metrics


ROOT = Path(__file__).resolve().parents[1]


class NoProteomeRewardFeedback(SystemFeedback):
    def chemostat(self, condition_id):
        result = super().chemostat(condition_id)
        if result["status"] == "optimal":
            result["reward"] = -min(result["flux_loss"], 100)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(3), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--variant", choices=["full", "no_kl", "no_replay", "no_proteome"], default="full")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed + 1000 * args.fold)
    destination = ROOT / f"outputs/experiments/grpo/fold_{args.fold}/seed_{args.seed}/{args.variant}"
    destination.mkdir(parents=True, exist_ok=False)
    snapshot = destination / "code_snapshot"
    snapshot.mkdir()
    source_hashes = {}
    for name in ("train_grpo.py", "ecgem.py", "system_feedback.py", "molecular.py", "train_molecular.py"):
        source = ROOT / "code" / name
        shutil.copy2(source, snapshot / name)
        source_hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    (destination / "run_metadata.json").write_text(json.dumps(
        {"arguments": vars(args), "source_sha256": source_hashes,
         "system_manifest_sha256": hashlib.sha256((ROOT / "outputs/metadata/system_data_manifest.json").read_bytes()).hexdigest(),
         "molecular_manifest_sha256": hashlib.sha256((ROOT / "outputs/metadata/molecular_data_manifest.json").read_bytes()).hexdigest()}, indent=2
    ))
    feedback = (NoProteomeRewardFeedback if args.variant == "no_proteome" else SystemFeedback)(args.fold)
    order = pd.read_csv(ROOT / "data/features/query_order.csv")
    features = torch.as_tensor(np.load(ROOT / "data/features/molecular_features.npy"), device="cuda")
    query_indices = pd.Index(order.query_id).get_indexer(feedback.queries.query_id)
    molecular = pd.read_csv(ROOT / "data/raw/molecular_queries.csv")
    molecular_indices = pd.Index(order.query_id).get_indexer(molecular.query_id)
    if np.any(query_indices < 0) or np.any(molecular_indices < 0):
        raise ValueError("Missing molecular-policy features")
    query_features = features[query_indices]
    all_molecular_features = features[molecular_indices]
    targets = torch.as_tensor(molecular.y_log10.to_numpy(dtype=np.float32), device="cuda")
    train_indices = torch.as_tensor(np.flatnonzero(molecular.split.eq("train")), device="cuda")
    validation_indices = torch.as_tensor(np.flatnonzero(molecular.split.eq("validation")), device="cuda")
    model = MolecularPolicy().cuda()
    supervised = ROOT / f"outputs/experiments/molecular_supervised/seed_{args.seed}/checkpoint.pt"
    model.load_state_dict(torch.load(supervised, weights_only=True)["state_dict"])
    model.eval()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(("mean_head", "scale_head")))
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=1e-5, weight_decay=0)
    with torch.no_grad():
        reference_mean, reference_scale = model(query_features)
        reference_mean, reference_scale = reference_mean.clone(), reference_scale.clone()
        initial_validation_mean, _ = model(all_molecular_features[validation_indices])
        initial_validation_rmse = torch.mean((initial_validation_mean - targets[validation_indices]) ** 2).sqrt().item()
    baseline_values = reference_mean.cpu().numpy().copy()
    initial_validation, _ = feedback.evaluate(baseline_values, "validation")
    validation_trace = [{"update": 0, "molecular_rmse": initial_validation_rmse,
                         "retention_eligible": True, **initial_validation}]
    best_reward, selected_step = initial_validation["reward"], 0

    def save_checkpoint(update):
        torch.save({"state_dict": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                    "selected_update": update, "fold": args.fold, "seed": args.seed,
                    "variant": args.variant, "controlled_queries": len(query_indices)}, destination / "checkpoint.pt")

    save_checkpoint(0)
    effective_updates, zero_groups, candidate_calls = 0, 0, 0
    start = time.monotonic()
    termination = "completed_requested_updates"
    trace_path = destination / "training_trace.jsonl"
    for step in range(1, args.updates + 1):
        condition_id = int(rng.choice(feedback.fold["chemostat"]["train"]))
        assay_id = int(rng.choice(feedback.fold["growth"]["train"]))
        block = rng.choice(len(query_indices), size=min(32, len(query_indices)), replace=False)
        with torch.no_grad():
            old_mean, old_scale = model(query_features)
            old_distribution = Normal(old_mean[block], old_scale[block])
            actions = old_distribution.sample((8,))
            old_log_probability = old_distribution.log_prob(actions).sum(-1)
            vectors = old_mean.repeat(8, 1)
            vectors[:, block] = actions
        rewards, details = [], []
        for vector in vectors.cpu().numpy():
            reward, detail = feedback.reward(vector, condition_id, assay_id)
            rewards.append(reward)
            details.append(detail)
        candidate_calls += len(rewards)
        reward_tensor = torch.tensor(rewards, dtype=torch.float32, device="cuda")
        dispersion = reward_tensor.std(unbiased=False)
        loss_value, post_kl, clip_fraction = None, None, None
        if dispersion.item() <= 1e-8:
            zero_groups += 1
        else:
            advantages = ((reward_tensor - reward_tensor.mean()) / (dispersion + 1e-8)).detach()
            before_update = deepcopy(model.state_dict())
            mean, scale = model(query_features)
            log_probability = Normal(mean[block], scale[block]).log_prob(actions).sum(-1)
            ratios = (log_probability - old_log_probability).exp()
            surrogate = torch.minimum(ratios * advantages, ratios.clamp(0.8, 1.2) * advantages).mean()
            kl = gaussian_kl(mean, scale, reference_mean, reference_scale)
            replay = train_indices[torch.randint(len(train_indices), (128,), device="cuda")]
            replay_mean, replay_scale = model(all_molecular_features[replay])
            replay_loss = gaussian_nll(replay_mean, replay_scale, targets[replay])
            beta = 0 if args.variant == "no_kl" else 0.02
            replay_weight = 0 if args.variant == "no_replay" else 0.1
            loss = -surrogate + beta * kl + replay_weight * replay_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite continuous-policy objective")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                new_mean, new_scale = model(query_features)
                post_kl = gaussian_kl(new_mean, new_scale, reference_mean, reference_scale).item()
                new_log_ratio = Normal(new_mean[block], new_scale[block]).log_prob(actions).sum(-1) - old_log_probability
                clip_fraction = ((new_log_ratio.exp() < 0.8) | (new_log_ratio.exp() > 1.2)).float().mean().item()
            if post_kl > 1 or new_log_ratio.abs().max().item() > 20:
                model.load_state_dict(before_update)
                termination = "stability_limit_restored_previous_actor"
            else:
                effective_updates += 1
            loss_value = loss.item()
        record = {"update": step, "rewards": rewards, "reward_mean": float(np.mean(rewards)),
                  "reward_std": dispersion.item(), "block": block.tolist(), "objective_loss": loss_value,
                  "post_update_reference_kl": post_kl, "post_update_clip_fraction": clip_fraction,
                  "candidate_details": details, "elapsed_seconds": time.monotonic() - start,
                  "cumulative_solver_calls": feedback.model._m2s_solver_calls}
        with trace_path.open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        if step % 10 == 0 or step == args.updates or termination != "completed_requested_updates":
            with torch.inference_mode():
                center, _ = model(query_features)
                validation_mean, _ = model(all_molecular_features[validation_indices])
                molecular_rmse = torch.mean((validation_mean - targets[validation_indices]) ** 2).sqrt().item()
            validation, _ = feedback.evaluate(center.cpu().numpy(), "validation")
            eligible = molecular_rmse <= initial_validation_rmse + 0.05
            validation_trace.append({"update": step, "molecular_rmse": molecular_rmse,
                                     "retention_eligible": eligible, **validation})
            if eligible and validation["reward"] > best_reward:
                best_reward, selected_step = validation["reward"], step
                save_checkpoint(step)
            pd.DataFrame(validation_trace).to_csv(destination / "validation_trace.csv", index=False)
            print(f"GRPO fold={args.fold} seed={args.seed} update={step} validation_reward={validation['reward']:.5f} selected={selected_step} effective={effective_updates} solver_calls={feedback.model._m2s_solver_calls} elapsed={time.monotonic() - start:.1f}s", flush=True)
        if termination != "completed_requested_updates":
            break
    torch.save({"state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "last_update": step}, destination / "last_actor.pt")
    model.load_state_dict(torch.load(destination / "checkpoint.pt", weights_only=True)["state_dict"])
    with torch.inference_mode():
        selected_mean, selected_scale = model(query_features)
        test_mask = molecular.split.eq("test").to_numpy()
        test_mean, test_scale = model(all_molecular_features[test_mask])
    systems = {}
    for name, values in (("B0", None), ("B1", baseline_values), ("B2", selected_mean.cpu().numpy())):
        summary, predictions = feedback.evaluate(values, "test")
        systems[name] = summary
        (destination / f"system_{name}_predictions.json").write_text(json.dumps(predictions, indent=2))
    test = molecular.loc[test_mask, ["query_id", "protein_cluster", "y_log10"]].copy()
    test["predicted_log10_kcat"] = test_mean.cpu().numpy()
    test["predicted_scale_log10"] = test_scale.cpu().numpy()
    test["data_kind"] = "ACTUAL_POST_TRAINED_MODEL_TEST"
    test.to_csv(destination / "molecular_test_predictions.csv", index=False)
    molecular_result = metrics(test.y_log10.to_numpy(), test.predicted_log10_kcat.to_numpy(), test.predicted_scale_log10.to_numpy())
    result = {"data_kind": "ACTUAL_GRPO_TRAINING_AND_EVALUATION", "fold": args.fold, "seed": args.seed,
              "variant": args.variant, "requested_updates": args.updates, "updates_run": step,
              "effective_updates": effective_updates, "selected_update": selected_step,
              "zero_advantage_groups": zero_groups, "training_candidates": candidate_calls,
              "total_solver_calls": feedback.model._m2s_solver_calls, "seconds": time.monotonic() - start,
              "termination": termination, "molecular_test": molecular_result, "systems_test": systems,
              "hyperparameters": {"group_size": 8, "contexts_per_group": 2, "block_size": min(32, len(query_indices)),
                                  "learning_rate": 1e-5, "kl_weight": 0 if args.variant == "no_kl" else 0.02,
                                  "replay_weight": 0 if args.variant == "no_replay" else 0.1,
                                  "proteome_reward": args.variant != "no_proteome",
                                  "molecular_retention_margin": 0.05, "max_reference_kl": 1.0, "max_abs_log_ratio": 20}}
    (destination / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
