import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models import DiffusionModel, EnergyModel, GaussianDiffusion


def cifar10_loader(data_dir: str, batch_size: int) -> DataLoader:
    transform = transforms.Compose(
        [transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)]
    )
    dataset = datasets.CIFAR10(data_dir, train=True, download=True, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)


def train_energy(loader: DataLoader, epochs: int, learning_rate: float, device: torch.device) -> EnergyModel:
    model = EnergyModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for epoch in range(epochs):
        total = 0.0
        for real, _ in loader:
            real = real.to(device)
            negative = model.sample(real.shape[0], steps=20, step_size=0.1, device=device)
            real_energy = model(real)
            negative_energy = model(negative)
            loss = real_energy.mean() - negative_energy.mean() + 1e-4 * (
                real_energy.square().mean() + negative_energy.square().mean()
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"energy epoch {epoch + 1}/{epochs}: {total / len(loader):.4f}")
    return model


def train_diffusion(loader: DataLoader, epochs: int, learning_rate: float, device: torch.device) -> GaussianDiffusion:
    diffusion = GaussianDiffusion(DiffusionModel()).to(device)
    optimizer = torch.optim.AdamW(diffusion.model.parameters(), lr=learning_rate)
    for epoch in range(epochs):
        total = 0.0
        for images, _ in loader:
            loss = diffusion.training_loss(images.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"diffusion epoch {epoch + 1}/{epochs}: {total / len(loader):.4f}")
    return diffusion


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("energy", "diffusion", "both"), default="both")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = cifar10_loader(args.data_dir, args.batch_size)
    output = Path(args.checkpoint_dir)
    output.mkdir(parents=True, exist_ok=True)
    if args.model in ("energy", "both"):
        model = train_energy(loader, args.epochs, args.learning_rate, device)
        torch.save(model.state_dict(), output / "energy_model.pt")
    if args.model in ("diffusion", "both"):
        diffusion = train_diffusion(loader, args.epochs, args.learning_rate, device)
        torch.save(diffusion.model.state_dict(), output / "diffusion_model.pt")


if __name__ == "__main__":
    main()
