"""PyTorch adaptation of the published EnzymeTuning conditional GAN architecture."""

import numpy as np
import torch
from torch import nn


class Generator(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        layers = []
        for incoming, outgoing in ((128, 128), (128, 256), (256, 512)):
            layers.extend([nn.Linear(incoming, outgoing), nn.LeakyReLU(0.2),
                           nn.BatchNorm1d(outgoing, eps=1e-3, momentum=0.2), nn.Dropout(0.5)])
        layers.extend([nn.Linear(512, dimension), nn.Tanh()])
        self.layers = nn.Sequential(*layers)

    def forward(self, noise, labels):
        return self.layers(torch.cat([noise, labels], dim=1))


class Discriminator(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        layers = []
        for incoming, outgoing in ((dimension + 1, 32), (32, 64), (64, 128)):
            layers.extend([nn.Linear(incoming, outgoing), nn.LeakyReLU(0.2), nn.Dropout(0.4)])
        layers.append(nn.Linear(128, 1))
        self.layers = nn.Sequential(*layers)

    def forward(self, vectors, labels):
        return self.layers(torch.cat([vectors, labels], dim=1))


def initialize(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(module.bias)


def fit_and_sample(population, scores, sample_count, seed):
    """Fit 500 adversarial epochs; sample the explicitly high-score class (+1)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    labels = np.where(scores > np.median(scores), 1.0, -1.0).astype(np.float32)
    if len(np.unique(labels)) != 2:
        raise ValueError("A constant-score population cannot train a conditional high-score model")
    indices = rng.permutation(len(population))[:int(0.9 * len(population))]
    training = population[indices]
    low, high = float(training.min()), float(training.max())
    if high <= low:
        raise ValueError("Constant parameter population")
    normalized = torch.as_tensor(2 * (training - low) / (high - low) - 1,
                                 dtype=torch.float32, device="cuda")
    classes = torch.as_tensor(labels[indices, None], device="cuda")
    generator = Generator(population.shape[1]).cuda()
    discriminator = Discriminator(population.shape[1]).cuda()
    generator.apply(initialize)
    discriminator.apply(initialize)
    generator_optimizer = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    discriminator_optimizer = torch.optim.Adam(discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    criterion = nn.BCEWithLogitsLoss()
    history = []
    for epoch in range(500):
        epoch_accuracy, last_d, last_g = [], None, None
        for _ in range(max(1, len(training) // 50)):
            selected = torch.randint(len(training), (25,), device="cuda")
            real, label = normalized[selected], classes[selected]
            generator.eval()
            discriminator.train()
            with torch.no_grad():
                fake = generator(torch.randn(25, 127, device="cuda"), label)
            for values, targets in ((real, torch.ones(25, 1, device="cuda")),
                                    (fake, torch.zeros(25, 1, device="cuda"))):
                discriminator_optimizer.zero_grad(set_to_none=True)
                logits = discriminator(values, label)
                loss = criterion(logits, targets)
                loss.backward()
                discriminator_optimizer.step()
                epoch_accuracy.append(((logits.detach() > 0) == (targets > 0.5)).float().mean().item())
                last_d = loss.item()
            for parameter in discriminator.parameters():
                parameter.requires_grad_(False)
            generator.train()
            generator_optimizer.zero_grad(set_to_none=True)
            requested = torch.randint(2, (50, 1), device="cuda").float() * 2 - 1
            generated = generator(torch.randn(50, 127, device="cuda"), requested)
            generator_loss = criterion(discriminator(generated, requested),
                                       torch.ones(50, 1, device="cuda"))
            generator_loss.backward()
            generator_optimizer.step()
            for parameter in discriminator.parameters():
                parameter.requires_grad_(True)
            last_g = generator_loss.item()
        history.append({"epoch": epoch + 1, "discriminator_loss_last_batch": last_d,
                        "generator_loss_last_batch": last_g,
                        "discriminator_accuracy": float(np.mean(epoch_accuracy))})
        if epoch >= 200 and np.mean([row["discriminator_accuracy"] for row in history[-200:]]) >= 0.9:
            break
    generator.eval()
    with torch.inference_mode():
        output = generator(torch.randn(sample_count, 127, device="cuda"),
                           torch.ones(sample_count, 1, device="cuda")).cpu().numpy()
    samples = (output + 1) * (high - low) / 2 + low
    metadata = {"epochs": len(history), "training_population": len(training),
                "class_counts": {"high_score_plus_one": int((labels == 1).sum()),
                                 "low_score_minus_one": int((labels == -1).sum())},
                "global_log10_min": low, "global_log10_max": high,
                "generated_condition": 1, "latent_dimension": 127,
                "scaling": "global min/max, as in author helper.py",
                "adaptation": "same architecture and median labels; high-score +1 condition selected explicitly"}
    return samples, generator, metadata, history
