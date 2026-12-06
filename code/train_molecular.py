"""Train the Gaussian MLP on frozen molecular features with cluster-held-out tests."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from molecular import MolecularPolicy, gaussian_nll


ROOT = Path(__file__).resolve().parents[1]


def evaluate(model, features, targets, indices):
    model.eval()
    with torch.inference_mode():
        mean, scale = model(features[indices])
        loss = gaussian_nll(mean, scale, targets[indices]).item()
    return loss, mean.cpu().numpy(), scale.cpu().numpy()


def metrics(observed, mean, scale):
    error = mean - observed
    result = {"log10_rmse": float(np.sqrt(np.mean(error ** 2))),
              "log10_mae": float(np.mean(np.abs(error))),
              "pcc": float(np.corrcoef(observed, mean)[0, 1]),
              "r2": float(1 - np.sum(error ** 2) / np.sum((observed - observed.mean()) ** 2)),
              "gaussian_nll": float(np.mean(0.5 * (error / scale) ** 2 + np.log(scale) + 0.5 * np.log(2 * np.pi))),
              "coverage90": float(np.mean(np.abs(error) <= 1.6448536269514722 * scale)),
              "mean_scale_log10": float(np.mean(scale)), "test_queries": len(observed)}
    if not all(np.isfinite(value) for value in result.values()):
        raise ValueError("Nonfinite molecular metrics")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 3407])
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    if not torch.cuda.is_available():
        raise RuntimeError("The requested GPU runtime is unavailable")
    data = pd.read_csv(ROOT / "data/raw/molecular_queries.csv")
    if data.groupby("protein_cluster").split.nunique().max() != 1:
        raise ValueError("A protein cluster spans multiple data partitions")
    order = pd.read_csv(ROOT / "data/features/query_order.csv")
    feature_rows = pd.Index(order.query_id).get_indexer(data.query_id)
    if np.any(feature_rows < 0):
        raise ValueError("Missing molecular features")
    features = torch.as_tensor(np.load(ROOT / "data/features/molecular_features.npy")[feature_rows], device="cuda")
    targets = torch.as_tensor(data.y_log10.to_numpy(dtype=np.float32), device="cuda")
    splits = {name: torch.as_tensor(np.flatnonzero(data.split.eq(name)), device="cuda")
              for name in ("train", "validation", "test")}
    output = ROOT / "outputs/experiments/molecular_supervised"
    output.mkdir(parents=True, exist_ok=True)
    data_manifest_hash = hashlib.sha256((ROOT / "outputs/metadata/molecular_data_manifest.json").read_bytes()).hexdigest()
    summaries = []
    for seed in args.seeds:
        destination = output / f"seed_{seed}"
        destination.mkdir(exist_ok=False)
        torch.manual_seed(seed)
        model = MolecularPolicy().cuda()
        with torch.no_grad():
            model.input_mean[:320] = features[splits["train"], :320].mean(0)
            model.input_scale[:320] = features[splits["train"], :320].std(0).clamp_min(1e-5)
            model.mean_head.bias.fill_(targets[splits["train"]].mean().item())
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        best, stale, best_epoch = float("inf"), 0, 0
        history = []
        start = time.monotonic()
        for epoch in range(1, 101):
            model.train()
            shuffled = splits["train"][torch.randperm(len(splits["train"]), device="cuda")]
            total = 0.0
            for batch in shuffled.split(128):
                mean, scale = model(features[batch])
                loss = gaussian_nll(mean, scale, targets[batch])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite NLL at seed {seed}, epoch {epoch}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total += loss.item() * len(batch)
            validation, mean, _ = evaluate(model, features, targets, splits["validation"])
            observed = data.loc[data.split.eq("validation"), "y_log10"].to_numpy()
            validation_rmse = float(np.sqrt(np.mean((observed - mean) ** 2)))
            history.append({"epoch": epoch, "training_nll_without_constant": total / len(shuffled),
                            "validation_nll_without_constant": validation, "validation_log10_rmse": validation_rmse})
            if validation < best:
                best, stale, best_epoch = validation, 0, epoch
                torch.save({"state_dict": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                            "seed": seed, "epoch": epoch, "data_manifest_sha256": data_manifest_hash,
                            "architecture": "2368-512-256-128; Gaussian heads; sigma in [0.05,0.8]"},
                           destination / "checkpoint.pt")
            else:
                stale += 1
            if epoch % 10 == 0 or stale >= 15:
                print(f"MLP seed={seed} epoch={epoch} val_NLL={validation:.4f} val_RMSE={validation_rmse:.4f} elapsed={time.monotonic() - start:.1f}s", flush=True)
            if stale >= 15:
                break
        model.load_state_dict(torch.load(destination / "checkpoint.pt", weights_only=True)["state_dict"])
        _, mean, scale = evaluate(model, features, targets, splits["test"])
        test = data.loc[data.split.eq("test"), ["query_id", "protein_cluster", "y_log10"]].copy()
        test["predicted_log10_kcat"], test["predicted_scale_log10"] = mean, scale
        test["data_kind"] = "ACTUAL_SUPERVISED_MODEL_TEST"
        test.to_csv(destination / "test_predictions.csv", index=False)
        result = metrics(test.y_log10.to_numpy(), mean, scale)
        result.update({"seed": seed, "best_epoch": best_epoch, "epochs_run": epoch,
                       "validation_nll_without_constant": best, "seconds": time.monotonic() - start,
                       "data_kind": "ACTUAL_SUPERVISED_MODEL_TEST", "split": "MMseqs_40pct_80pct_coverage",
                       "checkpoint_sha256": hashlib.sha256((destination / "checkpoint.pt").read_bytes()).hexdigest(),
                       "optimizer": "AdamW lr=3e-4 weight_decay=1e-4; batch=128; gradient_norm_limit=1",
                       "selection": "minimum validation Gaussian NLL; patience=15; max_epochs=100"})
        (destination / "metrics.json").write_text(json.dumps(result, indent=2))
        pd.DataFrame(history).to_csv(destination / "history.csv", index=False)
        summaries.append(result)
        (output / "summary.json").write_text(json.dumps(summaries, indent=2))
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
