"""
Grad-CAM (Gradient-Weighted Class Activation Mapping) Implementation.

Computes genuine class activation maps using the gradients of the target convolutional layer
of the trained RoadHazardCNN model:
1. Computes feature map activations A^k and gradients dY^c / dA^k for predicted class c.
2. Global average pools gradients to compute importance weights alpha_k^c.
3. Computes weighted combination: L_GradCAM = ReLU( sum_k alpha_k^c * A^k ).
4. Normalizes heatmap and overlays on original image.
"""

import io
import base64
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.cm as cm


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_handles = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        h1 = self.target_layer.register_forward_hook(forward_hook)
        h2 = self.target_layer.register_full_backward_hook(backward_hook)
        self.hook_handles.extend([h1, h2])

    def remove_hooks(self):
        for h in self.hook_handles:
            h.remove()

    def generate_cam(self, input_tensor: torch.Tensor, target_class: int = None) -> np.ndarray:
        """
        Generates Grad-CAM heatmap for the given input tensor.
        input_tensor: shape (1, 3, H, W)
        """
        self.model.eval()
        self.model.zero_grad()

        # Forward pass
        logits = self.model(input_tensor)

        if target_class is None:
            target_class = torch.argmax(logits, dim=-1).item()

        # Backward pass for the score of the target class
        score = logits[0, target_class]
        score.backward()

        # Gradients: (1, Channels, H_feat, W_feat)
        # Activations: (1, Channels, H_feat, W_feat)
        grads = self.gradients[0].cpu().numpy()
        acts = self.activations[0].cpu().numpy()

        # Global average pool gradients along spatial dimensions to get channel weights
        weights = np.mean(grads, axis=(1, 2))  # (Channels,)

        # Weighted combination of activation maps
        cam = np.zeros(acts.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * acts[i]

        # Apply ReLU to only consider features having positive influence on the target class
        cam = np.maximum(cam, 0)

        # Normalize between 0 and 1
        cam_min, cam_max = np.min(cam), np.max(cam)
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam, target_class


def image_to_base64(image_pil: Image.Image) -> str:
    buffered = io.BytesIO()
    image_pil.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{img_str}"


def generate_gradcam_visualizations(
    model,
    target_layer,
    pil_img: Image.Image,
    input_tensor: torch.Tensor,
    class_names: list = None
) -> dict:
    """
    Generates side-by-side visualization package:
    - Original resized image (base64)
    - Normalized Jet heatmap (base64)
    - Transparent Overlay (base64)
    - Predicted class and confidence
    """
    if class_names is None:
        class_names = ["Plain", "Pothole"]

    grad_cam = GradCAM(model, target_layer)
    try:
        cam, pred_class_idx = grad_cam.generate_cam(input_tensor)
    finally:
        grad_cam.remove_hooks()

    # Model probability
    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=-1)[0].cpu().numpy()
        confidence = float(probs[pred_class_idx]) * 100.0

    orig_resized = pil_img.resize((224, 224)).convert("RGB")
    orig_np = np.array(orig_resized) / 255.0

    # Resize CAM to match original image dimensions
    cam_pil = Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224), Image.Resampling.BILINEAR)
    cam_resized = np.array(cam_pil) / 255.0

    # Apply colormap (jet)
    try:
        import matplotlib as mpl
        colormap = mpl.colormaps["jet"]
    except Exception:
        colormap = cm.get_cmap("jet")
    heatmap = colormap(cam_resized)[:, :, :3]  # RGB

    # Overlay: 0.6 original + 0.4 heatmap
    overlay = 0.55 * orig_np + 0.45 * heatmap
    overlay = np.clip(overlay, 0, 1)

    heatmap_pil = Image.fromarray((heatmap * 255).astype(np.uint8))
    overlay_pil = Image.fromarray((overlay * 255).astype(np.uint8))

    return {
        "predicted_class": class_names[pred_class_idx],
        "confidence": round(confidence, 1),
        "class_probabilities": {
            class_names[i]: round(float(probs[i]) * 100, 1) for i in range(len(class_names))
        },
        "original_image_base64": image_to_base64(orig_resized),
        "heatmap_base64": image_to_base64(heatmap_pil),
        "overlay_base64": image_to_base64(overlay_pil),
        "explanation_note": (
            "Grad-CAM computes spatial gradients from the final convolutional layer (conv4) to highlight "
            "regions that strongly influenced the CNN's decision. It illustrates model attribution and does "
            "not prove physical causation. Note: Grad-CAM is strictly for image visual analysis and is separate from tabular models."
        )
    }
