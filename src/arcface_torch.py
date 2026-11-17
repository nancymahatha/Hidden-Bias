"""Load the InsightFace ArcFace baseline (buffalo_l w600k_r50.onnx) as a real
torch ``nn.Module`` so Grad-CAM can backprop through it.

The pipeline uses ArcFace via onnxruntime, which has no autograd graph. This
module converts the ONNX to an equivalent torch ``nn.Module`` with the original
weights preserved, giving a differentiable forward pass. A fidelity check
compares the converted module's embedding against the original ONNX
(onnxruntime, via insightface) on sample aligned crops; the two must agree to a
cosine similarity of at least 0.99, otherwise the heatmaps would not be ArcFace's
real attention but an approximation.

Preprocessing note
------------------
The converted module expects exactly the same input the pipeline feeds the ONNX.
The pipeline's ``ArcFaceEmbedder`` calls insightface's ``get_feat``, which uses
``cv2.dnn.blobFromImages(..., 1.0/input_std, (input_mean,)*3, swapRB=True)``.
For buffalo_l that is ``input_mean = input_std = 127.5`` and ``swapRB = True``
(BGR -> RGB). So the input is an RGB 112x112 image scaled to ``(x - 127.5)/127.5``
as a (1, 3, 112, 112) float tensor. ``arcface_input_tensor`` reproduces this
exactly; it is NOT the same as ``model_zoo._to_tensor(img, "bgr")``, which keeps
BGR order and a /127.5 scale but no channel swap - feeding that to the ONNX
lowers the embedding cosine to ~0.94 and would make the heatmaps untrustworthy.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from model_zoo import ARCFACE_MODEL_FILE  # noqa: E402

# buffalo_l w600k_r50 input normalisation (from insightface get_feat).
ARCFACE_INPUT_MEAN = 127.5
ARCFACE_INPUT_STD = 127.5

# Cached converted module so we do not re-convert the 174 MB graph every run.
CACHE = PROJECT_ROOT / "models" / "arcface_onnx2torch.pt"


def arcface_input_tensor(bgr_image: np.ndarray) -> torch.Tensor:
    """Build the exact ArcFace input tensor (matches insightface get_feat).

    ``bgr_image`` is a uint8 BGR image as returned by ``cv2.imread``. Returns a
    (1, 3, 112, 112) float tensor in [-1, 1] with RGB channel order.
    """
    image = cv2.resize(bgr_image, (112, 112))
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
    blob = (rgb - ARCFACE_INPUT_MEAN) / ARCFACE_INPUT_STD
    blob = blob.transpose(2, 0, 1)[None]
    return torch.from_numpy(np.ascontiguousarray(blob)).float()


def _convert() -> nn.Module:
    import onnx
    from onnx2torch import convert

    onnx_model = onnx.load(str(ARCFACE_MODEL_FILE))
    return convert(onnx_model)


def load_arcface_torch(force: bool = False) -> nn.Module:
    """Return a torch nn.Module implementing ArcFace, converted from the ONNX.

    Loads from a local cache unless ``force`` is set. The returned module's
    ``forward(x)`` takes a (1, 3, 112, 112) tensor in [-1, 1] (BGR) and returns
    the 512-d embedding.
    """
    if CACHE.exists() and not force:
        try:
            return torch.load(str(CACHE), map_location="cpu", weights_only=False)
        except Exception as exc:  # fall through to re-convert on any cache error
            print(f"  (arcface cache load failed, re-converting: {exc})")
    module = _convert()
    try:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        torch.save(module, str(CACHE))
        print(f"  cached converted ArcFace -> {CACHE.name}")
    except Exception as exc:  # cache is best-effort
        print(f"  (arcface cache save skipped: {exc})")
    return module


def fidelity_check(module: nn.Module, n: int = 6) -> float:
    """Min cosine similarity between the converted module and the original ONNX.

    The reference is the pipeline's own ``ArcFaceEmbedder`` (insightface
    ``get_feat``), which is what produced the fairness scores. The converted
    module is fed the *identical* preprocessed tensor via ``arcface_input_tensor``.
    A value >= 0.99 means the conversion preserved ArcFace's behaviour and the
    heatmaps are genuinely ArcFace's attention.
    """
    from model_zoo import ArcFaceEmbedder
    import cv2

    ref = ArcFaceEmbedder().model
    crops_dir = PROJECT_ROOT / "data" / "processed" / "retinaface_aligned"
    files = sorted(crops_dir.glob("*.jpg"))[:n]
    sims: list[float] = []
    module.eval()
    with torch.no_grad():
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                continue
            tensor = arcface_input_tensor(img)
            out = module(tensor)
            if isinstance(out, (tuple, list)):
                out = out[0]
            emb_t = torch.nn.functional.normalize(out[0].float(), dim=0).numpy()
            emb_o = ref.get_feat(img).reshape(-1)
            emb_o = emb_o / np.linalg.norm(emb_o)
            sims.append(float(np.dot(emb_t, emb_o)))
    return min(sims) if sims else 0.0


if __name__ == "__main__":
    m = load_arcface_torch()
    score = fidelity_check(m)
    print(f"ArcFace ONNX->torch conversion done. fidelity min cosine = {score:.4f}")
    verdict = "OK" if score >= 0.99 else "FAILED - do not trust the heatmaps"
    print(f"fidelity: {verdict}")
