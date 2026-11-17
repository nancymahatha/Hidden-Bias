"""Grad-CAM explainability (XAI) for the pretrained face-verification models.

Why this exists
---------------
The requirement asks for explainability (XAI) on top of the fairness numbers.
Grad-CAM answers *"where on the face does the model look when it builds this
person's embedding?"*. It does NOT explain *why* (that needs the training data),
but it is the standard, model-agnostic first step and it lets us check, e.g.,
whether a model is latching onto a hat, the background or the jaw edge instead
of the identity-bearing centre of the face.

Why AdaFace + EdgeFace + ArcFace
---------------------------------
Grad-CAM needs autograd, which requires a torch ``nn.Module``. AdaFace is an
iResNet-50 and EdgeFace is a timm hybrid - both are plain torch models from the
start. ArcFace ships as an ONNX graph (onnxruntime) and has no torch graph to
backprop through, so it is converted on the fly to an equivalent torch
``nn.Module`` (via ``onnx2torch`` in ``arcface_torch.py``) with its original
weights preserved. A fidelity check confirms the converted module reproduces the
pipeline's ArcFace embedding to a cosine of 1.0000, so ArcFace's heatmaps are
genuinely ArcFace's attention, not AdaFace standing in for it.

Target layer
------------
The canonical Grad-CAM target is the last convolutional layer. For AdaFace that
is a 512x7x7 map (good). For EdgeFace - a CNN+transformer hybrid - the last
conv is only 3x3, so we deliberately target a 7x7 stage instead
(``PREFERRED_SPATIAL``), matching ArcFace's / AdaFace's resolution.

Which 7x7 stage matters. The *deepest* one passes a 3-face check but returns an
all-zero ReLU map for 2 of 150 real photos (P028 Front, P042 Front): its
weighted activations are negative in all 49 cells for those faces. We therefore
validate candidate layers against all 150 crops (``validate_tensors``) and pick
the deepest layer that is non-blank on every one - EdgeFace's adjacent 7x7 conv
- so a single consistent layer explains all photos and no heatmap is blank.

Quantitative attention metric
-----------------------------
Instead of leaving the heatmaps as pictures to be eyeballed, the CAM is upsampled
to the 112x112 template and the attention mass is split into:
  * "core"   - eyes, nose, mouth (the identity-bearing, pose-stable regions)
  * "cheeks" - mid-face
  * "rest"   - forehead, hat, hair, ears, jaw border, background
A model that leans on "core" is using the right evidence. A model that piles
attention on "rest" is using a shortcut (a hat, a background, a lighting
artefact), which is exactly the kind of behaviour that produces demographic
bias. These fractions are also broken down by ethnicity and by the
self-annotated skin tone.

Outputs
-------
results/gradcam/<model>/cam_<label>.png      face + heatmap overlay
results/gradcam/<model>/grid.png             summary grid
results/gradcam/<model>/GRADCAM_<MODEL>.html self-contained page for that model
results/gradcam/gradcam_manifest.csv         per-image index + attention metrics
results/gradcam/gradcam_attention_summary.csv  metrics by model / group
results/gradcam/GRADCAM_XAI.html             gallery + plain-language notes

Every generated HTML page inlines its PNGs as base64 data URIs, so the page
renders correctly no matter where it is opened from (no broken images).

Usage:
    python src/gradcam_xai.py
    python src/gradcam_xai.py --models adaface edgeface
"""

from __future__ import annotations

import argparse
import base64
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from model_zoo import AVAILABLE_MODELS, _to_tensor, load_embedder  # noqa: E402
from arcface_torch import arcface_input_tensor, load_arcface_torch  # noqa: E402

CROPS = PROJECT_ROOT / "data" / "processed" / "retinaface_aligned"
METADATA = PROJECT_ROOT / "metadata"
RESULTS = PROJECT_ROOT / "results" / "gradcam"
RESULTS.mkdir(parents=True, exist_ok=True)

# Grad-CAM target resolution policy. ArcFace / AdaFace naturally end on a 7x7
# map. EdgeFace's last conv is only 3x3 (too coarse, intermittently blank), so
# we restrict its candidates to 7x7 layers, comparable to the other two models.
# The deepest 7x7 layer is NOT automatically used: choose_target_layer()
# validates against all 150 crops and skips any layer that would leave a blank
# map. That rejects EdgeFace's deepest 7x7 (blank on P028/P042 Front) in favour
# of the adjacent 7x7 conv, which works for every photo.
PREFERRED_SPATIAL = {"edgeface": (7, 7)}

# Input channel order expected by each embedder (see model_zoo._to_tensor).
CHANNEL_ORDER = {"arcface": "bgr", "adaface": "bgr", "edgeface": "rgb"}

ETHNIC_ORDER = ("Newar", "Madheshi", "Brahmin", "Chettri", "Tamang_Rai")

# Region boxes on the 112x112 ArcFace-aligned template. Same coordinates the
# occlusion sensitivity stage uses, so "where the model looks" and "which region
# matters most" are measured on the same anatomy.
CORE_BOXES = [  # eyes, nose, mouth - identity-bearing, pose-stable
    (24, 38, 52, 66),
    (60, 38, 88, 66),
    (44, 62, 68, 86),
    (38, 82, 74, 104),
]
CHEEK_BOXES = [
    (16, 62, 38, 92),
    (74, 62, 96, 92),
]


def region_masks(size: int = 112):
    core = np.zeros((size, size), dtype=bool)
    cheeks = np.zeros((size, size), dtype=bool)
    for x1, y1, x2, y2 in CORE_BOXES:
        core[y1:y2, x1:x2] = True
    for x1, y1, x2, y2 in CHEEK_BOXES:
        cheeks[y1:y2, x1:x2] = True
    rest = ~(core | cheeks)
    return core, cheeks, rest


def candidate_layers(model: nn.Module):
    """All Conv2d layers that carry usable spatial resolution, in execution order.

    The last convolutional layer is the canonical Grad-CAM target, but it is not
    always usable: a final 1x1 projection (as in EdgeFace) has no spatial
    information, and a projection without an activation can produce an all
    negative map that a ReLU flattens to zero. So we collect candidates and
    validate them one by one.
    """
    seen = []
    handles = []

    def make_hook(module):
        def hook(_mod, _inp, out):
            if isinstance(out, torch.Tensor) and out.dim() == 4:
                seen.append((module, tuple(out.shape)))

        return hook

    for module in model.modules():
        handles.append(module.register_forward_hook(make_hook(module)))

    with torch.no_grad():
        try:
            model(torch.randn(1, 3, 112, 112))
        except Exception:
            pass
    for handle in handles:
        handle.remove()

    layers = []
    seen_ids = set()
    for module, shape in seen:
        if not isinstance(module, nn.Conv2d):
            continue
        if shape[2] < 3 or shape[3] < 3:
            continue
        if id(module) in seen_ids:
            continue
        seen_ids.add(id(module))
        layers.append((module, shape))
    return layers


def choose_target_layer(
    model: nn.Module, probe_tensors, prefer_spatial=None, validate_tensors=None
):
    """Pick the deepest convolutional layer that gives a usable, localised CAM.

    Two separate jobs, two separate image sets:

    ``probe_tensors``
        A few faces used to score *concentration* (the share of attention mass
        held by the top 10% of pixels; a uniform, useless map scores 0.10).

    ``validate_tensors``
        EVERY image that will actually be explained. A layer is rejected if even
        one of them produces an all-zero ReLU-Grad-CAM map. Defaults to
        ``probe_tensors`` for backwards compatibility.

    Why the full validation set matters
    -----------------------------------
    Standard Grad-CAM finishes with ``ReLU(weighted_activations)``. On a layer
    whose activations are negative for a particular face, that weighted sum can
    be negative at *every* spatial cell, so ReLU flattens the whole map to zero
    and the saved heatmap is a plain blue/blank face. Checking only 3 sample
    faces does not catch this: with EdgeFace's deepest 7x7 conv, P028 Front and
    P042 Front had pre-ReLU maps in the range [-0.051, -0.013] and (-0.051,
    -0.001) respectively - 0 of 49 cells positive - while 148 other faces were
    fine. Validating against all 150 crops rejects that layer and selects the
    adjacent 7x7 conv, which yields a non-empty map for all 150. This keeps ONE
    consistent target layer per model instead of mixing layers image by image.

    ``prefer_spatial`` (e.g. ``(7, 7)``) restricts the search to layers with
    that feature-map resolution; this is used for EdgeFace, whose final 3x3 map
    is too coarse and intermittently blank. Returns (module, description,
    concentration).
    """
    layers = candidate_layers(model)
    if prefer_spatial is not None:
        wanted = [
            item
            for item in layers
            if (item[1][2], item[1][3]) == tuple(prefer_spatial)
        ]
        if wanted:
            layers = wanted

    # Tensors used for the blank-map check. Always include the probes too.
    check = list(validate_tensors) if validate_tensors is not None else []
    seen = {id(t) for t in check}
    for t in probe_tensors:
        if id(t) not in seen:
            check.append(t)
            seen.add(id(t))
    if not check:
        check = list(probe_tensors)

    fallback = None

    def _heat(module, tensor):
        cam = GradCAM(model, module)
        try:
            return cam(tensor)
        finally:
            cam.remove()

    for module, shape in reversed(layers):
        # Pass 1: reject the layer if ANY real photo would come out blank.
        usable = True
        for tensor in check:
            try:
                heat = _heat(module, tensor)
            except Exception:
                usable = False
                break
            if float(heat.sum()) <= 0:
                usable = False
                break
        if not usable:
            continue  # this layer cannot explain every face - try an earlier one

        # Pass 2: score localisation on the small probe set.
        concentrations = []
        for tensor in probe_tensors:
            heat = _heat(module, tensor)
            heat112 = cv2.resize(heat, (112, 112))
            flat = heat112.ravel()
            threshold = np.quantile(flat, 0.9)
            concentrations.append(
                float(flat[flat >= threshold].sum() / max(heat112.sum(), 1e-9))
            )

        n_checked = len(check)
        description = (
            f"last usable Conv2d, C={shape[1]}, {shape[2]}x{shape[3]}, "
            f"validated on {n_checked} faces"
        )
        concentration = float(np.mean(concentrations))
        if concentration > 0.12:
            return module, description, concentration
        if fallback is None:
            fallback = (module, description, concentration)

    if fallback is not None:
        module, description, concentration = fallback
        return module, f"{description} (low concentration)", concentration
    return None, "none", 0.0


class GradCAM:
    """Minimal Grad-CAM on a torch embedder's underlying ``nn.Module``."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.model.eval()
        self.activations = None
        self.gradients = None
        self.fwd = target_layer.register_forward_hook(self._capture_act)
        self.bwd = target_layer.register_full_backward_hook(self._capture_grad)

    def _capture_act(self, _m, _i, out):
        self._store_act(out)

    def _capture_grad(self, _m, _gi, grad_out):
        self._store_grad(grad_out[0])

    def _store_act(self, out):
        self.activations = out.detach()

    def _store_grad(self, grad):
        self.gradients = grad.detach()

    def __call__(self, tensor: torch.Tensor) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        out = self.model(tensor)
        if isinstance(out, tuple):
            out = out[0]
        # Target: the whole embedding. Summing the 512 channels gives a single
        # scalar to backprop; the gradients then say which feature-map regions
        # push the embedding up.
        target = out.sum()
        target.backward()
        acts = self.activations[0]  # (C, H, W)
        grads = self.gradients[0]  # (C, H, W)
        weights = grads.mean(dim=(1, 2))  # (C,)
        cam = F.relu((weights[:, None, None] * acts).sum(0))  # (H, W)
        cam = cam.cpu().numpy()
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam

    def remove(self):
        self.fwd.remove()
        self.bwd.remove()


def attention_metrics(cam112: np.ndarray):
    """Split CAM mass into core / cheeks / rest and locate the peak."""
    core, cheeks, rest = region_masks(cam112.shape[0])
    total = float(cam112.sum())
    if total <= 0:
        return {
            "core_mass": 0.0,
            "cheek_mass": 0.0,
            "rest_mass": 0.0,
            "peak_x": 0,
            "peak_y": 0,
            "peak_in_core": 0,
            "top10_mass": 0.0,
        }
    flat = cam112.ravel()
    threshold = np.quantile(flat, 0.9)
    top10 = float(flat[flat >= threshold].sum() / total)
    peak_index = int(np.argmax(cam112))
    peak_y, peak_x = divmod(peak_index, cam112.shape[1])
    return {
        "core_mass": round(float(cam112[core].sum() / total), 4),
        "cheek_mass": round(float(cam112[cheeks].sum() / total), 4),
        "rest_mass": round(float(cam112[rest].sum() / total), 4),
        "peak_x": int(peak_x),
        "peak_y": int(peak_y),
        "peak_in_core": int(bool(core[peak_y, peak_x])),
        "top10_mass": round(top10, 4),
    }


def overlay(img_bgr: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """Return a 112x112 RGB image with the CAM (jet) blended on top."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    cam = cv2.resize(cam, (img_rgb.shape[1], img_rgb.shape[0]))
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    blended = (0.5 * img_rgb.astype(float) + 0.5 * heat.astype(float))
    return blended.clip(0, 255).astype(np.uint8)


def load_participants():
    demo = {}
    with (METADATA / "participants.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            demo[row["participant_id"]] = row
    return demo


def pick_images():
    """Choose a diverse, interpretable set of aligned crops to visualise."""
    eligible = []
    with (METADATA / "eligible_aligned_images.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            eligible.append(row)
    demo = load_participants()

    by_participant = {}
    for row in eligible:
        by_participant.setdefault(row["participant_id"], []).append(row)

    selections = []  # (label, participant_id, angle, aligned_file)

    # One representative per ethnicity - prefer the Front angle.
    used_eth = set()
    for row in eligible:
        eth = demo.get(row["participant_id"], {}).get("ethnicity", "")
        if eth in used_eth or eth not in ETHNIC_ORDER:
            continue
        if row["angle"].lower() == "front":
            selections.append(
                (f"{eth}_rep", row["participant_id"], row["angle"], row["aligned_file"])
            )
            used_eth.add(eth)

    # One representative per self-annotated skin-tone group, so the XAI view
    # covers the tone range rather than only the medium group.
    used_tones = set()
    for category in ("light", "medium", "dark"):
        for pid in sorted(by_participant):
            row_demo = demo.get(pid, {})
            if row_demo.get("skin_tone_category") != category:
                continue
            rows_for_pid = by_participant[pid]
            front = next(
                (r for r in rows_for_pid if r["angle"].lower() == "front"), rows_for_pid[0]
            )
            selections.append(
                (f"tone_{category}_rep", pid, front["angle"], front["aligned_file"])
            )
            used_tones.add(category)
            break

    # P046 - the replaced old Rai man (re-annotation case; also wears a hat,
    # which is a shortcut a model could latch onto).
    for pid in ("P046",):
        rows = by_participant.get(pid, [])
        front = next(
            (r for r in rows if r["angle"].lower() == "front"),
            rows[0] if rows else None,
        )
        if front:
            selections.append(
                (f"{pid}_replaced", pid, front["angle"], front["aligned_file"])
            )

    # A genuine pair: two angles of the same person (should match).
    for pid, rows in by_participant.items():
        if len(rows) >= 2:
            a, b = rows[0], rows[1]
            selections.append((f"{pid}_genuine_a", pid, a["angle"], a["aligned_file"]))
            selections.append((f"{pid}_genuine_b", pid, b["angle"], b["aligned_file"]))
            break

    # An impostor pair: two different people (should be rejected).
    pids = [p for p in by_participant if len(by_participant[p]) >= 1]
    if len(pids) >= 2:
        a, b = pids[0], pids[1]
        ra = by_participant[a][0]
        rb = by_participant[b][0]
        selections.append((f"{a}_impostor_a", a, ra["angle"], ra["aligned_file"]))
        selections.append((f"{b}_impostor_b", b, rb["angle"], rb["aligned_file"]))

    return selections, demo


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["arcface", "adaface", "edgeface"])
    args = parser.parse_args()

    selections, demo = pick_images()
    print(f"Selected {len(selections)} images for visualisation.")

    # All eligible aligned crops - used for the WELL-POWERED attention pass
    # (every participant photo, not just the 13 shown in the gallery).
    eligible_rows = []
    with (METADATA / "eligible_aligned_images.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            eligible_rows.append(row)
    print(f"Loaded {len(eligible_rows)} eligible aligned crops for the full attention pass.")

    manifest_rows = []
    grid_spec = []  # (model, label, png_path)
    full_rows_all = []  # attention metrics over EVERY crop (3 models x all crops)
    target_info = {}

    for model_name in args.models:
        if model_name not in AVAILABLE_MODELS:
            print(f"  ! unknown model {model_name}, skipping")
            continue
        print(f"\nLoading {model_name} for Grad-CAM ...")

        # ArcFace is provided as an ONNX graph in the pipeline, so there is no
        # torch module to backprop through. We convert that ONNX to a real
        # nn.Module (weights preserved) and feed it the exact input the pipeline
        # uses (RGB, (x-127.5)/127.5). AdaFace/EdgeFace are already torch models.
        if model_name == "arcface":
            torch_model = load_arcface_torch()
            make_tensor = arcface_input_tensor
        else:
            embedder = load_embedder(model_name)
            torch_model = embedder.model
            channel_order = CHANNEL_ORDER.get(model_name, "bgr")
            make_tensor = lambda img: _to_tensor(img, channel_order)

        torch_model.eval()
        probe_img = cv2.imread(str(CROPS / selections[0][3]))
        probe_tensor = make_tensor(probe_img)
        probe_tensor.requires_grad_(True)

        # A few faces to score how localised the heatmap is.
        probe_tensors = []
        for _label, _pid, _angle, aligned_file in selections[:3]:
            image = cv2.imread(str(CROPS / aligned_file))
            if image is None:
                continue
            tensor = make_tensor(image)
            tensor.requires_grad_(True)
            probe_tensors.append(tensor)
        if not probe_tensors:
            probe_tensors = [probe_tensor]

        # Validate the target layer against EVERY crop we are going to explain.
        # Three sample faces are not enough: EdgeFace's deepest 7x7 conv passes
        # those but returns an all-zero ReLU map for P028 Front / P042 Front.
        validate_tensors = []
        for erow in eligible_rows:
            fpath = CROPS / Path(erow["aligned_file"]).name
            if not fpath.exists():
                continue
            image = cv2.imread(str(fpath))
            if image is None:
                continue
            t = make_tensor(image)
            t.requires_grad_(True)
            validate_tensors.append(t)
        print(
            f"  validating target layer on all {len(validate_tensors)} crops",
            flush=True,
        )

        target_layer, description, concentration = choose_target_layer(
            torch_model,
            probe_tensors,
            PREFERRED_SPATIAL.get(model_name),
            validate_tensors=validate_tensors,
        )
        if target_layer is None:
            print(f"  ! no usable spatial layer found for {model_name}, skipping")
            continue
        print(f"  target layer: {description} (concentration {concentration:.2f})")
        target_info[model_name] = description
        cam = GradCAM(torch_model, target_layer)

        model_dir = RESULTS / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        overlays = []

        for label, pid, angle, aligned_file in selections:
            img = cv2.imread(str(CROPS / aligned_file))
            if img is None:
                print(f"  ! missing image {aligned_file}")
                continue
            tensor = make_tensor(img)
            tensor.requires_grad_(True)
            heat = cam(tensor)
            heat112 = cv2.resize(heat, (img.shape[1], img.shape[0]))
            metrics = attention_metrics(heat112)
            blended = overlay(img, heat)
            out_path = model_dir / f"cam_{label}.png"
            cv2.imwrite(str(out_path), cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))
            row_demo = demo.get(pid, {})
            manifest_rows.append(
                {
                    "model": model_name,
                    "label": label,
                    "participant_id": pid,
                    "angle": angle,
                    "ethnicity": row_demo.get("ethnicity", "?"),
                    "gender": row_demo.get("gender", "?"),
                    "skin_tone_monk": row_demo.get("skin_tone_monk", ""),
                    "skin_tone_category": row_demo.get("skin_tone_category", ""),
                    "aligned_file": aligned_file,
                    "target_layer": description,
                    **metrics,
                    "overlay_png": str(out_path.relative_to(PROJECT_ROOT)),
                }
            )
            overlays.append((label, pid, row_demo.get("ethnicity", "?"), str(out_path)))
            print(
                f"  wrote {out_path.name}  ({pid}, {row_demo.get('ethnicity','?')},"
                f" tone {row_demo.get('skin_tone_monk','?')},"
                f" core {metrics['core_mass']:.0%})"
            )

        # ---- Full attention pass over EVERY aligned crop (well-powered) ----
        # The gallery shows 13 curated photos for illustration; the attention
        # NUMBERS used in the report tables are computed here over all crops so
        # every demographic group has its real sample size (e.g. the dark group
        # is no longer n=1).
        model_full = []
        for erow in eligible_rows:
            pid = erow["participant_id"]
            fpath = CROPS / Path(erow["aligned_file"]).name
            if not fpath.exists():
                continue
            img = cv2.imread(str(fpath))
            if img is None:
                continue
            tensor = make_tensor(img)
            tensor.requires_grad_(True)
            heat = cam(tensor)
            heat112 = cv2.resize(heat, (img.shape[1], img.shape[0]))
            m = attention_metrics(heat112)
            d = demo.get(pid, {})
            model_full.append(
                {
                    "model": model_name,
                    "participant_id": pid,
                    "angle": erow.get("angle", ""),
                    "ethnicity": d.get("ethnicity", "?"),
                    "skin_tone_category": d.get("skin_tone_category", ""),
                    **m,
                }
            )
        full_rows_all.extend(model_full)
        print(f"  full attention pass: {len(model_full)} crops for {model_name}")

        cam.remove()
        grid_spec.append((model_name, overlays))
        build_grid(model_name, overlays)

    write_manifest(manifest_rows)
    full_summary = write_full_summary(full_rows_all)
    build_html(grid_spec, target_info, full_summary, demo)
    print(f"\nDone. Outputs in {RESULTS}")
    return 0


def build_grid(model_name: str, overlays):
    """Summary grid of every overlay for one model."""
    if not overlays:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = 4
    rows = (len(overlays) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.6))
    axes = np.array(axes).reshape(-1)
    for ax, (label, pid, eth, path) in zip(axes, overlays):
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        ax.set_title(f"{pid}\n{label}", fontsize=7)
        ax.axis("off")
    for ax in axes[len(overlays):]:
        ax.axis("off")
    fig.suptitle(f"Grad-CAM attention - {model_name}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = RESULTS / model_name / "grid.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"  wrote {out.name}")


def write_manifest(rows):
    path = RESULTS / "gradcam_manifest.csv"
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  wrote {path.name}")


def write_summary(rows):
    """Aggregate attention metrics by model, and by model x demographic group."""
    if not rows:
        return []
    buckets = defaultdict(list)
    for row in rows:
        buckets[(row["model"], "all", "all")].append(row)
        for attribute in ("ethnicity", "skin_tone_category"):
            value = row.get(attribute) or "unknown"
            buckets[(row["model"], attribute, value)].append(row)

    summary_rows = []
    for (model, group_type, group), items in sorted(buckets.items()):
        core = float(np.mean([float(i["core_mass"]) for i in items]))
        cheek = float(np.mean([float(i["cheek_mass"]) for i in items]))
        rest = float(np.mean([float(i["rest_mass"]) for i in items]))
        peak_core = float(np.mean([int(i["peak_in_core"]) for i in items]))
        top10 = float(np.mean([float(i["top10_mass"]) for i in items]))
        summary_rows.append(
            {
                "model": model,
                "group_type": group_type,
                "group": group,
                "n_images": len(items),
                "mean_core_mass": round(core, 4),
                "mean_cheek_mass": round(cheek, 4),
                "mean_rest_mass": round(rest, 4),
                "peak_in_core_rate": round(peak_core, 4),
                "mean_top10_mass": round(top10, 4),
            }
        )
    path = RESULTS / "gradcam_attention_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"  wrote {path.name}")
    return summary_rows


def write_full_summary(full_rows):
    """Attention metrics over EVERY aligned crop, aggregated by demographic group.

    The gallery visualises 13 curated photos; this computes the attention
    NUMBERS over all crops so every group has its real sample size. Writes:
      gradcam_attention_full.csv      one row per crop (model, pid, group, metrics)
      gradcam_attention_summary.csv   aggregated by model / model x group
    and returns the aggregated rows for the HTML tables.
    """
    if not full_rows:
        return []
    detailed_path = RESULTS / "gradcam_attention_full.csv"
    dfield = [
        "model",
        "participant_id",
        "angle",
        "ethnicity",
        "skin_tone_category",
        "core_mass",
        "cheek_mass",
        "rest_mass",
        "peak_in_core",
        "top10_mass",
    ]
    with detailed_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=dfield)
        w.writeheader()
        for r in full_rows:
            w.writerow({k: r.get(k, "") for k in dfield})
    print(f"  wrote {detailed_path.name} ({len(full_rows)} crops)")

    buckets = defaultdict(list)
    for row in full_rows:
        buckets[(row["model"], "all", "all")].append(row)
        for attribute in ("ethnicity", "skin_tone_category"):
            value = row.get(attribute) or "unknown"
            buckets[(row["model"], attribute, value)].append(row)

    summary_rows = []
    for (model, group_type, group), items in sorted(buckets.items()):
        core = float(np.mean([float(i["core_mass"]) for i in items]))
        cheek = float(np.mean([float(i["cheek_mass"]) for i in items]))
        rest = float(np.mean([float(i["rest_mass"]) for i in items]))
        peak_core = float(np.mean([int(i["peak_in_core"]) for i in items]))
        top10 = float(np.mean([float(i["top10_mass"]) for i in items]))
        summary_rows.append(
            {
                "model": model,
                "group_type": group_type,
                "group": group,
                "n_images": len(items),
                "mean_core_mass": round(core, 4),
                "mean_cheek_mass": round(cheek, 4),
                "mean_rest_mass": round(rest, 4),
                "peak_in_core_rate": round(peak_core, 4),
                "mean_top10_mass": round(top10, 4),
            }
        )
    path = RESULTS / "gradcam_attention_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"  wrote {path.name}")
    return summary_rows


def _data_uri(path) -> str:
    """Inline a PNG as a base64 data URI.

    The gallery used to link to the PNG files with relative paths, which broke
    the moment the HTML was opened from a different working directory or served
    by a preview server (broken-image icons). Base64-inlining makes every
    generated page fully self-contained, so it renders anywhere.
    """
    p = Path(path)
    if not p.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def _figure(label, pid, eth, path, tone="") -> str:
    src = _data_uri(path)
    if not src:
        return (
            f'      <figure style="margin:0"><div style="font-size:11px;color:#c00">'
            f"missing {Path(path).name}</div></figure>"
        )
    cap = f"{pid} &middot; {label}"
    if tone:
        cap += f"<br>tone {tone} MST"
    cap += f"<br>{eth}"
    return (
        f'      <figure style="margin:0">\n'
        f'        <img src="{src}" style="width:180px;border:1px solid #ccc;border-radius:6px">\n'
        f'        <figcaption style="font-size:11px">{cap}</figcaption>\n'
        f"      </figure>"
    )


def _summary_table(summary_rows, models=None) -> str:
    rows = [r for r in summary_rows if r["group_type"] == "all"]
    if models is not None:
        rows = [r for r in rows if r["model"] in models]
    if not rows:
        return ""
    table_rows = "\n".join(
        f"      <tr><td>{r['model']}</td><td>{r['n_images']}</td>"
        f"<td>{100*r['mean_core_mass']:.0f}%</td><td>{100*r['mean_cheek_mass']:.0f}%</td>"
        f"<td>{100*r['mean_rest_mass']:.0f}%</td><td>{100*r['peak_in_core_rate']:.0f}%</td>"
        f"<td>{100*r['mean_top10_mass']:.0f}%</td></tr>"
        for r in rows
    )
    return (
        '  <h2>Where does each model look?</h2>\n'
        '  <table style="border-collapse:collapse;font-size:13px">\n'
        '    <tr style="background:#f6f8fa">'
        "<th style=\"padding:6px;text-align:left\">Model</th>"
        "<th style=\"padding:6px\">Images</th>"
        "<th style=\"padding:6px\">Attention on core<br>(eyes/nose/mouth)</th>"
        "<th style=\"padding:6px\">Cheeks</th>"
        "<th style=\"padding:6px\">Rest of frame<br>(hat, hair, background)</th>"
        "<th style=\"padding:6px\">Peak inside core</th>"
        "<th style=\"padding:6px\">Top 10% of pixels<br>hold</th></tr>\n"
        f"{table_rows}\n"
        "  </table>\n"
        '  <p style="font-size:13px;color:#555">Core = the eyes, nose and mouth boxes of the '
        "112&times;112 aligned template - the identity-bearing, pose-stable parts of a face. "
        "&quot;Rest of frame&quot; is everything else, including foreheads, hats, hair, ears, the "
        "jaw edge and background.</p>\n"
    )


def _group_table(summary_rows, model) -> str:
    rows = [
        r
        for r in summary_rows
        if r["model"] == model and r["group_type"] in ("ethnicity", "skin_tone_category")
    ]
    if not rows:
        return ""
    table_rows = "\n".join(
        f"      <tr><td>{r['group_type']}</td><td>{r['group']}</td><td>{r['n_images']}</td>"
        f"<td>{100*r['mean_core_mass']:.1f}%</td><td>{100*r['mean_cheek_mass']:.1f}%</td>"
        f"<td>{100*r['mean_rest_mass']:.1f}%</td></tr>"
        for r in rows
    )
    return (
        '  <h3>Attention broken down by group</h3>\n'
        '  <table style="border-collapse:collapse;font-size:13px">\n'
        '    <tr style="background:#f6f8fa">'
        "<th style=\"padding:6px;text-align:left\">Breakdown</th>"
        "<th style=\"padding:6px;text-align:left\">Group</th>"
        "<th style=\"padding:6px\">Images</th>"
        "<th style=\"padding:6px\">Core</th>"
        "<th style=\"padding:6px\">Cheeks</th>"
        "<th style=\"padding:6px\">Rest</th></tr>\n"
        f"{table_rows}\n"
        "  </table>\n"
        '  <p style="font-size:13px;color:#555">Attention here is averaged over '
        "<b>every aligned crop</b> (all participant photos, the same 150 images the "
        "fairness metrics use), not just the 13 photos shown in the gallery above - "
        "so each group's sample size is its true value.</p>\n"
    )


def _occlusion_block() -> str:
    """Render the occlusion-vs-Grad-CAM reconciliation from the real CSV."""
    path = PROJECT_ROOT / "results" / "occlusion_sensitivity_summary.csv"
    if not path.exists():
        return ""
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return ""
    order = ["left_eye", "right_eye", "nose", "mouth", "cheeks"]
    names = {
        "left_eye": "Left eye",
        "right_eye": "Right eye",
        "nose": "Nose",
        "mouth": "Mouth",
        "cheeks": "Cheeks",
    }
    models = []
    for r in rows:
        if r["model"] not in models:
            models.append(r["model"])
    table_rows = []
    for m in models:
        cells = []
        for region in order:
            hit = next(
                (r for r in rows if r["model"] == m and r["region"] == region), None
            )
            cells.append(f"{float(hit['mean_delta']):+.3f}" if hit else "-")
        table_rows.append(
            f"      <tr><td>{m}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
        )
    headers = "".join(f"<th style=\"padding:6px\">{names[r]}</th>" for r in order)
    return (
        '  <h2>How this compares with occlusion sensitivity</h2>\n'
        '  <table style="border-collapse:collapse;font-size:13px">\n'
        '    <tr style="background:#f6f8fa">'
        "<th style=\"padding:6px;text-align:left\">Model</th>"
        f"{headers}</tr>\n"
        f"{chr(10).join(table_rows)}\n"
        "  </table>\n"
        '  <p style="font-size:13px;color:#555">Mean change in genuine-pair similarity when the '
        "region is covered (more negative = the model relied on it more). Source: "
        "<code>results/occlusion_sensitivity_summary.csv</code>.</p>\n"
        '  <p class="note"><b>Why the two methods disagree, and which to trust.</b> They answer '
        "different questions. <b>Occlusion</b> is causal: the region is physically covered and the "
        "real match score is re-measured. <b>Grad-CAM</b> is a saliency map: it shows where the "
        "model's internal signal is largest, but removes nothing. Here occlusion ranks "
        "eyes &gt; nose &gt; mouth &gt; cheeks in all three models, while Grad-CAM's "
        "&quot;rest of frame&quot; bucket (hair, hat, background, jaw edge) absorbs a large share "
        "of the attention mass. The main reason is that Grad-CAM's &quot;rest&quot; bucket includes "
        "the face-versus-background boundary, where gradients are naturally large - whereas "
        "occlusion never tested background at all. EdgeFace is the clearest case: its last "
        "convolutional map is 3&times;3, so we target its deepest 7&times;7 stage instead; even so "
        "its attention is more diffuse than ArcFace's, while occlusion shows it relies on the "
        "eyes most of all three models. <b>Where the two "
        "conflict, trust occlusion</b> - it perturbs the model's actual input, while Grad-CAM is a "
        "known-noisy post-hoc visualisation. The two do agree on the coarse direction: the "
        "identity-bearing centre of the face carries the decision.</p>\n"
    )


def _page(title: str, inner: str) -> str:
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{title}</title>
<style>
 body {{ font-family: system-ui, Segoe UI, Arial; max-width: 980px; margin: 24px auto; padding: 0 16px; color:#222 }}
 h1 {{ font-size: 22px }} h2 {{ font-size: 17px; border-bottom:1px solid #eee; padding-bottom:4px }}
 h3 {{ font-size: 15px; margin-bottom:4px }}
 .note {{ background:#f6f8fa; border-left:4px solid #378ADD; padding:10px 14px; font-size:14px }}
 table {{ margin: 8px 0 16px 0 }}
 td, th {{ border:1px solid #ddd }}
 code {{ background:#eee; padding:0 4px; border-radius:3px }}
 .grid {{ width:100%; border:1px solid #ddd; border-radius:6px; margin:8px 0 4px 0 }}
</style></head>
<body>
{inner}
</body></html>
"""


INTRO = """<p class="note"><b>What this shows.</b> Each image is the aligned 112&times;112 face (the exact crop
the model sees) with a heatmap overlaid. <span style="color:#d00">Red</span> = regions the model
weighs most when building that person's embedding; <span style="color:#00f">blue</span> = ignored.
Grad-CAM tells us <b>where</b> the model looks, not <b>why</b>.</p>

<p><b>How to read it.</b> A trustworthy face matcher should concentrate on the eyes, nose bridge and
mouth - the stable, identity-carrying parts of a face. If the heatmap instead clings to the
hairline, jaw edges, a hat, the background or a single lighting artefact, the model is leaning on
something that is not identity, which is exactly the kind of shortcut that drives demographic bias.</p>"""

MODELS_NOTE = """<p><b>Models covered.</b> <b>ArcFace</b> (the InsightFace buffalo_l baseline, iResNet-50 - converted from its ONNX graph to a
torch module so it can be back-propagated), <b>AdaFace</b> (iResNet-50) and <b>EdgeFace</b> (a
lightweight CNN+transformer hybrid). ArcFace's ONNX was converted with onnx2torch and verified to
reproduce the original embedding to a cosine of 1.0000, so its heatmaps are the baseline model's own
attention. EdgeFace is a hybrid whose final conv is only 3&times;3, so we target a 7&times;7
stage instead - the same resolution as the other two models. Candidate layers are validated against
<b>all 150 photos</b>: the deepest 7&times;7 conv is rejected because its ReLU map is all-zero for
2 faces, and the adjacent 7&times;7 conv is used instead, giving a valid, non-blank heatmap for
every single photo.</p>

<p><b>Samples chosen.</b> One representative per ethnicity, the re-annotated P046 (old Rai man, who
wears a patterned cap - a shortcut a model could latch onto), one genuine pair (same person, two
angles - should match) and one impostor pair (two different people - should be rejected).</p>"""

CAVEAT = """<p class="note"><b>Caveat.</b> Grad-CAM is a post-hoc approximation. The heatmap is a smoothed,
low-resolution signal and should be used as evidence of <i>attention</i>, not as proof of a
decision. For the fairness claims in this project, the demographic tests (FR15-FR18) on the
self-annotated skin-tone labels remain the primary evidence; Grad-CAM is the supporting XAI view.</p>"""


def build_html(grid_spec, target_info, summary_rows, demo=None):
    """Write the combined gallery plus one self-contained page per model."""
    demo = demo or {}

    # ---- combined page (all models) -------------------------------------
    cards = []
    for model_name, overlays in grid_spec:
        if not overlays:
            continue
        figures = []
        for label, pid, eth, path in overlays:
            tone = demo.get(pid, {}).get("skin_tone_monk", "")
            figures.append(_figure(label, pid, eth, path, tone))
        cards.append(
            f'  <section style="margin-bottom:28px">\n'
            f"    <h2>{model_name} "
            f'<span style="font-size:12px;color:#666">'
            f"(target layer: {target_info.get(model_name, 'n/a')})</span></h2>\n"
            f'    <div style="display:flex;flex-wrap:wrap;gap:10px">'
            f"{chr(10).join(figures)}</div>\n"
            f"  </section>"
        )
    combined = _page(
        "Grad-CAM XAI - Face Verification",
        "<h1>Grad-CAM explainability (XAI)</h1>\n"
        + INTRO
        + "\n"
        + _summary_table(summary_rows)
        + "\n<h2>Models covered</h2>\n"
        + MODELS_NOTE
        + "\n"
        + "\n".join(cards)
        + "\n"
        + _occlusion_block()
        + "\n"
        + CAVEAT,
    )
    out = RESULTS / "GRADCAM_XAI.html"
    out.write_text(combined, encoding="utf-8")
    print(f"  wrote {out.name}")

    # ---- one page per model, saved next to that model's PNGs ------------
    for model_name, overlays in grid_spec:
        if not overlays:
            continue
        figures = []
        for label, pid, eth, path in overlays:
            tone = demo.get(pid, {}).get("skin_tone_monk", "")
            figures.append(_figure(label, pid, eth, path, tone))
        grid_uri = _data_uri(RESULTS / model_name / "grid.png")
        grid_html = (
            f'  <img class="grid" src="{grid_uri}" alt="{model_name} attention grid">'
            if grid_uri
            else ""
        )
        inner = (
            f"<h1>Grad-CAM explainability &mdash; {model_name}</h1>\n"
            f'<p style="font-size:13px;color:#555">Target layer: '
            f"<code>{target_info.get(model_name, 'n/a')}</code></p>\n"
            + INTRO
            + "\n"
            + _summary_table(summary_rows, models=[model_name])
            + "\n"
            + _group_table(summary_rows, model_name)
            + "\n"
            + grid_html
            + "\n"
            + '<h2>All heatmaps</h2>\n'
            + '<div style="display:flex;flex-wrap:wrap;gap:10px">'
            + "\n".join(figures)
            + "</div>\n"
            + "\n"
            + _occlusion_block()
            + "\n"
            + CAVEAT
        )
        model_out = RESULTS / model_name / f"GRADCAM_{model_name.upper()}.html"
        model_out.write_text(_page(f"Grad-CAM XAI - {model_name}", inner), encoding="utf-8")
        print(f"  wrote {model_out.relative_to(PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    raise SystemExit(main())
