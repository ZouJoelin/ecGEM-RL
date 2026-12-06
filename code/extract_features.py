"""Cache frozen ESM2 residue means and radius-two Morgan fingerprints."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import esm
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
import torch


ROOT = Path(__file__).resolve().parents[1]
os.environ["TORCH_HOME"] = str(ROOT / ".cache/torch")
os.environ["HF_HOME"] = str(ROOT / ".cache/huggingface")


def main():
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("ESM feature extraction requires the requested GPU")
    queries = pd.read_csv(ROOT / "data/raw/all_feature_queries.csv")
    proteins = queries[["protein_id", "sequence"]].drop_duplicates().sort_values("protein_id")
    destination = ROOT / "data/features"
    destination.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(ROOT / ".cache/torch/hub"))
    with torch.serialization.safe_globals([argparse.Namespace]):
        model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    model = model.cuda().eval()
    converter = alphabet.get_batch_converter()
    chunks = []
    positions = {row.protein_id: index for index, row in enumerate(proteins.itertuples())}
    for row in proteins.itertuples():
        for start in range(0, len(row.sequence), 1022):
            chunks.append((row.protein_id, row.sequence[start:start + 1022]))
    chunks.sort(key=lambda item: len(item[1]))
    sums = np.zeros((len(proteins), 320), dtype=np.float64)
    counts = np.zeros(len(proteins), dtype=int)
    batches, batch, longest = [], [], 0
    for chunk in chunks:
        candidate_longest = max(longest, len(chunk[1]) + 2)
        if batch and candidate_longest * (len(batch) + 1) > 8192:
            batches.append(batch)
            batch, longest = [], 0
        batch.append(chunk)
        longest = max(longest, len(chunk[1]) + 2)
    if batch:
        batches.append(batch)
    start = time.monotonic()
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for index, batch in enumerate(batches):
            _, strings, tokens = converter(batch)
            output = model(tokens.cuda(), repr_layers=[6], return_contacts=False)
            representations = output["representations"][6]
            for offset, ((identifier, _), sequence) in enumerate(zip(batch, strings)):
                length = len(sequence)
                sums[positions[identifier]] += representations[offset, 1:length + 1].float().sum(0).cpu().numpy()
                counts[positions[identifier]] += length
            if (index + 1) % 25 == 0 or index + 1 == len(batches):
                print(f"ESM batches {index + 1}/{len(batches)}: {time.monotonic() - start:.1f}s", flush=True)
    if np.any(counts == 0):
        raise ValueError("Empty protein embedding")
    embeddings = (sums / counts[:, None]).astype(np.float32)
    np.save(destination / "protein_embeddings.npy", embeddings)
    proteins[["protein_id"]].to_csv(destination / "protein_order.csv", index=False)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    structures = {smiles: generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(smiles)).astype(np.float32)
                  for smiles in queries.smiles.unique()}
    features = np.empty((len(queries), 2368), dtype=np.float32)
    for index, row in enumerate(queries.itertuples()):
        features[index, :320] = embeddings[positions[row.protein_id]]
        features[index, 320:] = structures[row.smiles]
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite molecular features")
    np.save(destination / "molecular_features.npy", features)
    queries[["query_id", "protein_id", "split"]].to_csv(destination / "query_order.csv", index=False)
    checkpoint = ROOT / ".cache/torch/hub/checkpoints/esm2_t6_8M_UR50D.pt"
    metadata = {"encoder": "esm2_t6_8M_UR50D", "encoder_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "encoder_frozen": True, "representation_layer": 6, "pooling": "residue mean, excluding BOS/EOS/padding",
                "long_sequences": "non-overlapping chunks of at most 1022 residues; residue-weighted mean",
                "autocast": "bfloat16, float32 residue sums", "morgan_radius": 2,
                "morgan_bits": 2048, "proteins": len(proteins), "chunks": len(chunks),
                "queries": len(queries), "feature_shape": list(features.shape),
                "seconds": time.monotonic() - start, "data_kind": "REAL_FROZEN_MOLECULAR_FEATURES"}
    (ROOT / "outputs/metadata/molecular_feature_manifest.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
