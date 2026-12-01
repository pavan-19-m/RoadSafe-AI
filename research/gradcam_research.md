# Grad-CAM Research & Methodology

- **Reference:** Selvaraju et al. (2017), *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, IEEE ICCV, DOI `10.1109/ICCV.2017.74`.
- **Implementation (`backend/app/ml/gradcam.py`):** Hooks forward activations `A^k` and backward gradients `dY^c / dA^k` at `RoadHazardCNN.conv4`, global-average-pools gradients to compute channel weights `alpha_k^c`, computes `ReLU(sum_k alpha_k^c * A^k)`, normalizes `[0, 1]`, resizes to original image dimensions, and blends a `jet` colormap overlay.
- **Scope & Limitations:** Applies strictly to `RoadHazardCNN` (`Plain` vs `Pothole`). It never explains tabular HAKA predictions, and highlighted regions indicate model sensitivity rather than causal proof.
