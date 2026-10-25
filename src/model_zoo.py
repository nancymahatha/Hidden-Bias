"""Shared pretrained face-embedding models used by the verification pipeline.

Provides a uniform interface over three pretrained face recognition models so
that every downstream stage (pair scoring, evaluation, bootstrap, occlusion
sensitivity) can treat them identically:

    ArcFace  - InsightFace ``buffalo_l`` (w600k_r50), the baseline model.
    AdaFace  - IR-50 pretrained on MS1MV2 (official checkpoint).
    EdgeFace - ``edgeface_s_gamma_05``, a lightweight hybrid CNN-transformer.

Each embedder consumes BGR images (as returned by ``cv2.imread``) already
aligned to 112x112 and returns L2-normalised 512-dimensional embeddings, so
cosine similarity is a plain dot product downstream.
"""

from pathlib import Path
import sys

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = PROJECT_ROOT / "third_party"
MODELS_DIR = PROJECT_ROOT / "models"

for _vendored in (
    THIRD_PARTY / "pl_stub",
    THIRD_PARTY / "AdaFace",
    THIRD_PARTY / "edgeface",
):
    if str(_vendored) not in sys.path:
        sys.path.insert(0, str(_vendored))

ARCFACE_MODEL_FILE = (
    Path.home() / ".insightface" / "models" / "buffalo_l" / "w600k_r50.onnx"
)
ADAFACE_CHECKPOINT = MODELS_DIR / "adaface_ir50_ms1mv2.ckpt"
EDGEFACE_CHECKPOINT = (
    THIRD_PARTY / "edgeface" / "checkpoints" / "edgeface_s_gamma_05.pt"
)

INPUT_SIZE = (112, 112)
EMBEDDING_DIM = 512

AVAILABLE_MODELS = ("arcface", "adaface", "edgeface")


def _l2_normalise(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def _to_tensor(bgr_image: np.ndarray, channel_order: str) -> torch.Tensor:
    """Scale a uint8 image to [-1, 1] and return a (1, 3, H, W) tensor."""
    image = cv2.resize(bgr_image, INPUT_SIZE)
    image = image.astype(np.float32)
    if channel_order == "rgb":
        image = image[:, :, ::-1]
    image = (image / 255.0 - 0.5) / 0.5
    image = np.transpose(image, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0).float()


class ArcFaceEmbedder:
    """InsightFace ArcFace baseline (matches the original pipeline exactly)."""

    name = "arcface"

    def __init__(self):
        from insightface.model_zoo import get_model

        self.model = get_model(str(ARCFACE_MODEL_FILE))
        self.model.prepare(ctx_id=-1)

    def embed(self, images):
        vectors = [self.model.get_feat(image).reshape(-1) for image in images]
        return _l2_normalise(np.stack(vectors))


class AdaFaceEmbedder:
    """AdaFace IR-50 (MS1MV2). Expects BGR input scaled to [-1, 1]."""

    name = "adaface"

    def __init__(self):
        import net

        model = net.build_model("ir_50")
        checkpoint = torch.load(
            str(ADAFACE_CHECKPOINT), map_location="cpu", weights_only=False
        )
        state_dict = {
            key[6:]: value
            for key, value in checkpoint["state_dict"].items()
            if key.startswith("model.")
        }
        model.load_state_dict(state_dict)
        model.eval()
        self.model = model

    def embed(self, images):
        batch = torch.cat([_to_tensor(image, "bgr") for image in images])
        with torch.no_grad():
            features, _ = self.model(batch)
        return _l2_normalise(features.numpy())


class EdgeFaceEmbedder:
    """EdgeFace-S (gamma=0.5). Expects RGB input scaled to [-1, 1]."""

    name = "edgeface"

    def __init__(self):
        from backbones import get_model

        model = get_model("edgeface_s_gamma_05")
        state_dict = torch.load(str(EDGEFACE_CHECKPOINT), map_location="cpu")
        model.load_state_dict(state_dict)
        model.eval()
        self.model = model

    def embed(self, images):
        batch = torch.cat([_to_tensor(image, "rgb") for image in images])
        with torch.no_grad():
            features = self.model(batch)
        return _l2_normalise(features.numpy())


_EMBEDDERS = {
    "arcface": ArcFaceEmbedder,
    "adaface": AdaFaceEmbedder,
    "edgeface": EdgeFaceEmbedder,
}


def load_embedder(name: str):
    if name not in _EMBEDDERS:
        raise ValueError(
            f"Unknown model '{name}'. Choose from: {', '.join(AVAILABLE_MODELS)}"
        )
    return _EMBEDDERS[name]()
