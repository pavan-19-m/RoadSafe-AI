"""Genuine Grad-CAM for RoadHazardCNN using forward & backward hooks on `conv4`."""

import io
from typing import List, Optional, Tuple
import matplotlib as mpl
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from .image_cnn import IMAGE_CLASSES, eval_transforms


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._handles = [
            target_layer.register_forward_hook(self._on_forward),
            target_layer.register_full_backward_hook(self._on_backward),
        ]

    def _on_forward(self, _module, _inp, output):
        self.activations = output.detach()

    def _on_backward(self, _module, _grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()

    def compute(self, input_tensor: torch.Tensor, target_class: Optional[int] = None) -> Tuple[np.ndarray, int, np.ndarray]:
        self.model.eval()
        self.model.zero_grad()

        logits = self.model(input_tensor)
        if not torch.isfinite(logits).all():
            raise ValueError("Grad-CAM requires finite model logits")
        probs = F.softmax(logits, dim=-1).detach().cpu().numpy()[0]
        pred_idx = int(np.argmax(probs))
        cls_idx = pred_idx if target_class is None else int(target_class)

        score = logits[0, cls_idx]
        score.backward()

        grads = self.gradients[0].cpu().numpy()   # (C, H, W)
        acts = self.activations[0].cpu().numpy()   # (C, H, W)
        if not np.isfinite(grads).all() or not np.isfinite(acts).all():
            raise ValueError("Grad-CAM received non-finite activations or gradients")
        weights = np.mean(grads, axis=(1, 2))      # (C,)

        cam = np.zeros(acts.shape[1:], dtype=np.float32)
        for k, w in enumerate(weights):
            cam += w * acts[k]
        cam = np.maximum(cam, 0.0)
        c_min, c_max = float(cam.min()), float(cam.max())
        self.last_is_constant = c_max <= c_min
        if c_max > c_min:
            cam = (cam - c_min) / (c_max - c_min)
        else:
            cam = np.zeros_like(cam)

        return cam, cls_idx, probs


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def run_gradcam_inference(
    model: torch.nn.Module,
    pil_img: Image.Image,
    target_class: Optional[int] = None,
    class_names: List[str] = IMAGE_CLASSES,
    target_layer: Optional[torch.nn.Module] = None,
    target_layer_name: str = "conv4",
    transform=eval_transforms,
) -> dict:
    rgb_img = pil_img.convert("RGB")
    orig_w, orig_h = rgb_img.size
    tensor = transform(rgb_img).unsqueeze(0).requires_grad_(True)
    layer = target_layer if target_layer is not None else model.conv4

    cam_engine = GradCAM(model, layer)
    try:
        cam, explained_idx, probs = cam_engine.compute(tensor, target_class=target_class)
        is_constant_heatmap = bool(getattr(cam_engine, "last_is_constant", False))
    finally:
        cam_engine.remove_hooks()

    pred_idx = int(np.argmax(probs))
    cam_resized = Image.fromarray((cam * 255).astype(np.uint8)).resize((orig_w, orig_h), Image.BILINEAR)
    cam_norm = np.asarray(cam_resized, dtype=np.float32) / 255.0

    jet_rgba = mpl.colormaps["jet"](cam_norm)
    heatmap_rgb = (jet_rgba[:, :, :3] * 255).astype(np.uint8)
    heatmap_img = Image.fromarray(heatmap_rgb)

    orig_arr = np.asarray(rgb_img, dtype=np.float32)
    overlay_arr = np.clip(0.58 * orig_arr + 0.42 * heatmap_rgb.astype(np.float32), 0, 255).astype(np.uint8)
    overlay_img = Image.fromarray(overlay_arr)

    return {
        "predicted_class": class_names[pred_idx],
        "target_class_explained": class_names[explained_idx],
        "confidence": round(float(probs[pred_idx]), 4),
        "probabilities": {c: round(float(p), 4) for c, p in zip(class_names, probs)},
        "target_layer": target_layer_name,
        "is_constant_heatmap": is_constant_heatmap,
        "heatmap_png": _pil_to_png_bytes(heatmap_img),
        "overlay_png": _pil_to_png_bytes(overlay_img),
        "explanation": (
            f"Grad-CAM highlights spatial regions in convolutional layer `{target_layer_name}` that positively influenced "
            f"the CNN score for '{class_names[explained_idx]}'. It is not causal proof."
        ),
    }
