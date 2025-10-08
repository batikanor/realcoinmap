from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import numpy as np

# Shared locations
WORKSPACE_ROOT = Path("/Users/batikanorpava/Documents/other_development/2025-10-07-culture-hackathon-berlin-stabi")
PRECOMPUTED_ROOT = WORKSPACE_ROOT / "experiment_2" / "precomputed_averages"


def load_and_resize_rgb(image_path: Path, target_size: Tuple[int, int]) -> np.ndarray | None:
    try:
        with Image.open(image_path) as im:
            im = im.convert("RGB").resize(target_size, Image.BILINEAR)
            return np.asarray(im, dtype=np.float32)
    except Exception:
        return None


def average_pixel_mean(image_paths: List[Path], target_size: Tuple[int, int]) -> Image.Image:
    acc: np.ndarray | None = None
    count = 0
    for p in image_paths:
        arr = load_and_resize_rgb(p, target_size)
        if arr is None:
            continue
        if acc is None:
            acc = np.zeros_like(arr, dtype=np.float32)
        acc += arr
        count += 1
    if acc is None or count == 0:
        raise ValueError("No valid images to average")
    acc /= float(count)
    acc = np.clip(acc, 0, 255).astype(np.uint8)
    return Image.fromarray(acc, mode="RGB")


def average_pixel_median(image_paths: List[Path], target_size: Tuple[int, int]) -> Image.Image:
    stacks: List[np.ndarray] = []
    for p in image_paths:
        arr = load_and_resize_rgb(p, target_size)
        if arr is not None:
            stacks.append(arr)
    if not stacks:
        raise ValueError("No valid images to median")
    stack = np.stack(stacks, axis=0)  # [N, H, W, C]
    med = np.median(stack, axis=0).astype(np.uint8)
    return Image.fromarray(med, mode="RGB")


SUPPORTED_METHODS: Dict[str, str] = {
    "pixel_mean": "Resize images and compute per-pixel mean in RGB space.",
    "pixel_median": "Resize images and compute per-pixel median (robust to outliers).",
}


def _load_clip_model():
    try:
        import torch  # type: ignore
        import open_clip  # type: ignore
    except Exception as e:
        raise ImportError("open_clip and torch are required for clip_prototype. Install with: pip install open-clip-torch torch --extra-index-url https://download.pytorch.org/whl/cpu") from e

    device = "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    model = model.eval().to(device)
    return model, preprocess, device


def average_clip_prototype(image_paths: List[Path], target_size: Tuple[int, int]) -> Image.Image:
    # Returns the existing image that is closest to the mean CLIP embedding
    model, preprocess, device = _load_clip_model()
    import torch  # type: ignore

    embs: List[torch.Tensor] = []
    valid_paths: List[Path] = []
    for p in image_paths:
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                t = preprocess(im).unsqueeze(0).to(device)
            with torch.no_grad():
                emb = model.encode_image(t)
                emb = emb / emb.norm(dim=-1, keepdim=True)
            embs.append(emb.squeeze(0).cpu())
            valid_paths.append(p)
        except Exception:
            continue
    if not embs:
        raise ValueError("No valid images for CLIP prototype")
    stack = torch.stack(embs, dim=0)  # [N, D]
    mean_emb = stack.mean(dim=0)
    mean_emb = mean_emb / mean_emb.norm()
    sims = (stack @ mean_emb)
    idx = int(torch.argmax(sims).item())
    # Return a resized copy of the prototype image as the representative
    with Image.open(valid_paths[idx]) as im:
        im = im.convert("RGB").resize(target_size, Image.BILINEAR)
        return im


SUPPORTED_METHODS.update({
    "clip_prototype": "Compute CLIP embeddings for all images, average the embeddings, and select the existing image whose embedding is nearest to the mean (a robust, realistic representative).",
})


METHOD_TO_FUNC = {
    "pixel_mean": average_pixel_mean,
    "pixel_median": average_pixel_median,
    "clip_prototype": average_clip_prototype,
}


def get_precomputed_path(method: str, mint: str) -> Path:
    return PRECOMPUTED_ROOT / method / f"{mint}.jpg"


def save_precomputed_image(method: str, mint: str, image: Image.Image) -> Path:
    out_path = get_precomputed_path(method, mint)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, format="JPEG", quality=90)
    return out_path


# --- NMF-based generative average ---
def average_nmf_parts(image_paths: List[Path], target_size: Tuple[int, int], num_parts: int = 16, l1_ratio: float = 0.0, max_iter: int = 300) -> Image.Image:
    try:
        from sklearn.decomposition import NMF  # type: ignore
    except Exception as e:
        raise ImportError("scikit-learn is required for nmf_parts. Install with: pip install scikit-learn") from e

    resized: List[np.ndarray] = []
    for p in image_paths:
        arr = load_and_resize_rgb(p, target_size)
        if arr is not None:
            resized.append(arr / 255.0)
    if not resized:
        raise ValueError("No valid images for NMF")

    h, w = target_size
    X = np.stack(resized, axis=0)  # [N, H, W, C]
    X = X.reshape(len(resized), -1)  # [N, H*W*C]

    # Ensure num_parts doesn't exceed available samples or features
    n_samples, n_features = X.shape
    num_parts = min(num_parts, n_samples, n_features)
    
    # Use appropriate init based on component count
    init_method = "nndsvda" if num_parts <= min(n_samples, n_features) else "random"
    
    # NMF learns non-negative parts W and activations H; we use the mean activation to synthesize a clean prototype
    nmf = NMF(n_components=num_parts, init=init_method, l1_ratio=l1_ratio, max_iter=max_iter, random_state=0)
    H = nmf.fit_transform(X)  # [N, K]
    W = nmf.components_      # [K, D]

    mean_activation = H.mean(axis=0)  # [K]
    reconstruction = np.dot(mean_activation, W)  # [D]
    reconstruction = np.clip(reconstruction, 0.0, 1.0)
    img_arr = (reconstruction.reshape(h, w, 3) * 255.0).astype(np.uint8)
    return Image.fromarray(img_arr, mode="RGB")


SUPPORTED_METHODS.update({
    "nmf_parts": "Learn additive parts with Non-negative Matrix Factorization and render the mean activation — a clean synthetic average that preserves coherent structure while reducing blur.",
})

METHOD_TO_FUNC.update({
    "nmf_parts": average_nmf_parts,
})


