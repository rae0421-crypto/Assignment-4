import base64
import io
import os
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from torchvision.transforms.functional import to_pil_image

from models import DiffusionModel, EnergyModel, GaussianDiffusion


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_DIR = os.getenv("CHECKPOINT_DIR", "checkpoints")
models: dict[str, torch.nn.Module] = {}


def load_checkpoint(model: torch.nn.Module, filename: str) -> torch.nn.Module:
    path = os.path.join(CHECKPOINT_DIR, filename)
    if not os.path.isfile(path):
        raise RuntimeError(f"Missing checkpoint: {path}. Run train.py first.")
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    return model.to(DEVICE).eval()


@asynccontextmanager
async def lifespan(_: FastAPI):
    models["energy"] = load_checkpoint(EnergyModel(), "energy_model.pt")
    denoiser = load_checkpoint(DiffusionModel(), "diffusion_model.pt")
    models["diffusion"] = GaussianDiffusion(denoiser).to(DEVICE).eval()
    yield
    models.clear()


app = FastAPI(title="CIFAR-10 Generative Models API", lifespan=lifespan)


class GenerateRequest(BaseModel):
    count: int = Field(default=1, ge=1, le=16)
    seed: int | None = None


def encode_images(images: torch.Tensor) -> list[str]:
    encoded = []
    for image in ((images.detach().cpu() + 1) / 2).clamp(0, 1):
        buffer = io.BytesIO()
        to_pil_image(image).save(buffer, format="PNG")
        encoded.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
    return encoded


def set_seed(seed: int | None) -> None:
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "device": str(DEVICE), "models": sorted(models)}


@app.post("/generate/energy")
def generate_energy(request: GenerateRequest) -> dict[str, object]:
    set_seed(request.seed)
    model = models.get("energy")
    if not isinstance(model, EnergyModel):
        raise HTTPException(status_code=503, detail="Energy model is not loaded")
    images = model.sample(request.count, device=DEVICE)
    return {"model": "energy", "count": request.count, "images": encode_images(images)}


@app.post("/generate/diffusion")
def generate_diffusion(request: GenerateRequest) -> dict[str, object]:
    set_seed(request.seed)
    diffusion = models.get("diffusion")
    if not isinstance(diffusion, GaussianDiffusion):
        raise HTTPException(status_code=503, detail="Diffusion model is not loaded")
    images = diffusion.sample(request.count, DEVICE)
    return {"model": "diffusion", "count": request.count, "images": encode_images(images)}
