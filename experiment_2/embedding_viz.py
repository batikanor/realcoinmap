"""
Embedding-based coin clustering and visualization.

This module computes CLIP embeddings for coins and provides
dimensionality reduction + interactive visualization.
"""
import base64
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
from PIL import Image


# Shared locations
WORKSPACE_ROOT = Path("/Users/batikanorpava/Documents/other_development/2025-10-07-culture-hackathon-berlin-stabi")
EMBEDDING_CACHE_DIR = WORKSPACE_ROOT / "experiment_2" / ".embedding_cache"


def _load_clip_model():
    """Load CLIP model for embedding computation."""
    try:
        import torch  # type: ignore
        import open_clip  # type: ignore
    except Exception as e:
        raise ImportError(
            "open_clip and torch are required. "
            "Install with: pip install open-clip-torch torch --extra-index-url https://download.pytorch.org/whl/cpu"
        ) from e

    device = "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    model = model.eval().to(device)
    return model, preprocess, device


def compute_clip_embeddings(
    image_paths: List[Path],
    cache_key: Optional[str] = None,
    force_recompute: bool = False,
) -> Tuple[np.ndarray, List[Path]]:
    """
    Compute CLIP embeddings for a list of images.

    Args:
        image_paths: List of paths to coin images
        cache_key: Optional cache identifier (e.g., mint name)
        force_recompute: If True, ignore cache and recompute

    Returns:
        embeddings: Array of shape [N, D] where D is embedding dimension
        valid_paths: List of paths for which embeddings were successfully computed
    """
    EMBEDDING_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Try to load from cache
    if cache_key and not force_recompute:
        cache_file = EMBEDDING_CACHE_DIR / f"{cache_key}_embeddings.npz"
        if cache_file.exists():
            try:
                data = np.load(cache_file, allow_pickle=True)
                cached_paths = [Path(p) for p in data["paths"]]
                # Only use cache if paths match
                if len(cached_paths) == len(image_paths) and all(p1 == p2 for p1, p2 in zip(cached_paths, image_paths)):
                    return data["embeddings"], cached_paths
            except Exception:
                pass  # Cache load failed, recompute

    # Compute embeddings
    model, preprocess, device = _load_clip_model()
    import torch  # type: ignore

    embeddings: List[np.ndarray] = []
    valid_paths: List[Path] = []

    for p in image_paths:
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                t = preprocess(im).unsqueeze(0).to(device)
            with torch.no_grad():
                emb = model.encode_image(t)
                emb = emb / emb.norm(dim=-1, keepdim=True)  # L2 normalize
            embeddings.append(emb.squeeze(0).cpu().numpy())
            valid_paths.append(p)
        except Exception:
            continue

    if not embeddings:
        raise ValueError("No valid images for embedding computation")

    embeddings_array = np.stack(embeddings, axis=0)  # [N, D]

    # Save to cache
    if cache_key:
        cache_file = EMBEDDING_CACHE_DIR / f"{cache_key}_embeddings.npz"
        np.savez(
            cache_file,
            embeddings=embeddings_array,
            paths=np.array([str(p) for p in valid_paths], dtype=object),
        )

    return embeddings_array, valid_paths


def reduce_dimensions_pca(embeddings: np.ndarray, n_components: int = 3) -> np.ndarray:
    """
    Reduce embedding dimensions using PCA.

    Args:
        embeddings: Array of shape [N, D]
        n_components: Target dimensionality (2 or 3)

    Returns:
        reduced: Array of shape [N, n_components]
    """
    from sklearn.decomposition import PCA  # type: ignore

    pca = PCA(n_components=n_components, random_state=42)
    reduced = pca.fit_transform(embeddings)
    return reduced


def reduce_dimensions_tsne(embeddings: np.ndarray, n_components: int = 3, perplexity: int = 30) -> np.ndarray:
    """
    Reduce embedding dimensions using t-SNE.

    Args:
        embeddings: Array of shape [N, D]
        n_components: Target dimensionality (2 or 3)
        perplexity: t-SNE perplexity parameter

    Returns:
        reduced: Array of shape [N, n_components]
    """
    from sklearn.manifold import TSNE  # type: ignore

    # Adjust perplexity if needed
    n_samples = embeddings.shape[0]
    perplexity = min(perplexity, (n_samples - 1) // 3)

    tsne = TSNE(n_components=n_components, perplexity=perplexity, random_state=42, max_iter=1000)
    reduced = tsne.fit_transform(embeddings)
    return reduced


def reduce_dimensions_umap(embeddings: np.ndarray, n_components: int = 3, n_neighbors: int = 15) -> np.ndarray:
    """
    Reduce embedding dimensions using UMAP.

    Args:
        embeddings: Array of shape [N, D]
        n_components: Target dimensionality (2 or 3)
        n_neighbors: UMAP n_neighbors parameter

    Returns:
        reduced: Array of shape [N, n_components]
    """
    try:
        import umap  # type: ignore
    except Exception as e:
        raise ImportError(
            "umap-learn is required. Install with: pip install umap-learn"
        ) from e

    # Adjust n_neighbors if needed
    n_samples = embeddings.shape[0]
    n_neighbors = min(n_neighbors, n_samples - 1)

    reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, random_state=42, min_dist=0.1)
    reduced = reducer.fit_transform(embeddings)
    return reduced


def image_to_data_uri(image_path: Path, max_size: int = 128, trim_borders: bool = False) -> str:
    """
    Convert image to base64 data URI for embedding in HTML.

    Args:
        image_path: Path to image file
        max_size: Maximum width/height for thumbnail
        trim_borders: Whether to trim uniform borders

    Returns:
        data_uri: Base64-encoded data URI
    """
    try:
        with Image.open(image_path) as im:
            im = im.convert("RGB")

            # Optionally trim borders
            if trim_borders:
                from app import trim_borders as trim_fn
                im = trim_fn(im, bg_threshold=8, mode="auto")

            # Create thumbnail
            im.thumbnail((max_size, max_size), Image.LANCZOS)

            # Encode as PNG
            buf = BytesIO()
            im.save(buf, format="PNG")
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/png;base64,{encoded}"
    except Exception:
        return ""


def create_scatter_plot_2d(
    coords_2d: np.ndarray,
    image_paths: List[Path],
    labels: Optional[np.ndarray] = None,
    point_size: int = 8,
    hover_image_size: int = 128,
    trim_borders: bool = False,
    title: str = "2D Embedding Visualization",
    show_images: bool = False,
):
    """
    Create interactive 2D scatter plot with optional image display.

    Args:
        coords_2d: Array of shape [N, 2]
        image_paths: List of image paths
        labels: Optional cluster labels for coloring
        point_size: Size of scatter points
        hover_image_size: Size of hover preview images
        trim_borders: Whether to trim borders in hover images
        title: Plot title
        show_images: If True, display actual images instead of dots

    Returns:
        plotly figure
    """
    try:
        import plotly.graph_objects as go  # type: ignore
    except Exception as e:
        raise ImportError("plotly is required. Install with: pip install plotly") from e

    # Prepare hover data
    hover_texts = []
    for path in image_paths:
        filename = path.name
        hover_texts.append(filename)

    # Create figure
    fig = go.Figure()

    if not show_images:
        # Traditional scatter plot with dots
        if labels is not None:
            # Color by cluster
            unique_labels = np.unique(labels)
            for label in unique_labels:
                mask = labels == label
                indices = np.where(mask)[0]
                fig.add_trace(go.Scatter(
                    x=coords_2d[mask, 0],
                    y=coords_2d[mask, 1],
                    mode='markers',
                    name=f'Cluster {label}',
                    text=[hover_texts[i] for i in indices],
                    marker=dict(size=point_size),
                    hovertemplate='<b>%{text}</b><extra></extra>',
                ))
        else:
            # Single color
            fig.add_trace(go.Scatter(
                x=coords_2d[:, 0],
                y=coords_2d[:, 1],
                mode='markers',
                text=hover_texts,
                marker=dict(size=point_size, color='steelblue'),
                hovertemplate='<b>%{text}</b><extra></extra>',
            ))
    else:
        # Scatter plot with images as markers
        # First add invisible scatter points for hover info
        if labels is not None:
            unique_labels = np.unique(labels)
            for label in unique_labels:
                mask = labels == label
                indices = np.where(mask)[0]
                fig.add_trace(go.Scatter(
                    x=coords_2d[mask, 0],
                    y=coords_2d[mask, 1],
                    mode='markers',
                    name=f'Cluster {label}',
                    text=[hover_texts[i] for i in indices],
                    marker=dict(size=1, opacity=0),
                    hovertemplate='<b>%{text}</b><extra></extra>',
                ))
        else:
            fig.add_trace(go.Scatter(
                x=coords_2d[:, 0],
                y=coords_2d[:, 1],
                mode='markers',
                text=hover_texts,
                marker=dict(size=1, opacity=0),
                hovertemplate='<b>%{text}</b><extra></extra>',
            ))

        # Add images as layout images
        # Calculate image size in data coordinates
        x_range = coords_2d[:, 0].max() - coords_2d[:, 0].min()
        y_range = coords_2d[:, 1].max() - coords_2d[:, 1].min()

        # Adjust image size based on number of points to avoid overcrowding
        n_points = len(image_paths)
        if n_points > 100:
            size_factor = 0.03
        elif n_points > 50:
            size_factor = 0.04
        else:
            size_factor = 0.06

        img_size_x = x_range * size_factor
        img_size_y = y_range * size_factor

        layout_images = []
        for idx, (coord, path) in enumerate(zip(coords_2d, image_paths)):
            # Generate data URI for image
            uri = image_to_data_uri(path, max_size=hover_image_size, trim_borders=trim_borders)
            if uri:
                layout_images.append(dict(
                    source=uri,
                    xref="x",
                    yref="y",
                    x=coord[0] - img_size_x/2,
                    y=coord[1] + img_size_y/2,
                    sizex=img_size_x,
                    sizey=img_size_y,
                    xanchor="left",
                    yanchor="top",
                    layer="above",
                ))

        fig.update_layout(images=layout_images)

    fig.update_layout(
        title=title,
        hovermode='closest',
        showlegend=(labels is not None),
        height=600,
    )

    return fig


def create_scatter_plot_3d(
    coords_3d: np.ndarray,
    image_paths: List[Path],
    labels: Optional[np.ndarray] = None,
    point_size: int = 8,
    hover_image_size: int = 128,
    trim_borders: bool = False,
    title: str = "3D Embedding Visualization",
    show_images: bool = False,
):
    """
    Create interactive 3D scatter plot with optional image display.

    Args:
        coords_3d: Array of shape [N, 3]
        image_paths: List of image paths
        labels: Optional cluster labels for coloring
        point_size: Size of scatter points
        hover_image_size: Size of hover preview images
        trim_borders: Whether to trim borders in hover images
        title: Plot title
        show_images: If True, use larger markers (3D doesn't support image overlays like 2D)

    Returns:
        plotly figure
    """
    try:
        import plotly.graph_objects as go  # type: ignore
    except Exception as e:
        raise ImportError("plotly is required. Install with: pip install plotly") from e

    # Prepare hover data
    hover_texts = []
    for path in image_paths:
        filename = path.name
        hover_texts.append(filename)

    # Create figure
    fig = go.Figure()

    # Note: 3D plots don't support image overlays like 2D, so we use larger markers when show_images is True
    marker_size = point_size * 3 if show_images else point_size

    if labels is not None:
        # Color by cluster
        unique_labels = np.unique(labels)
        for label in unique_labels:
            mask = labels == label
            indices = np.where(mask)[0]
            fig.add_trace(go.Scatter3d(
                x=coords_3d[mask, 0],
                y=coords_3d[mask, 1],
                z=coords_3d[mask, 2],
                mode='markers',
                name=f'Cluster {label}',
                text=[hover_texts[i] for i in indices],
                marker=dict(size=marker_size),
                hovertemplate='<b>%{text}</b><extra></extra>',
            ))
    else:
        # Single color
        fig.add_trace(go.Scatter3d(
            x=coords_3d[:, 0],
            y=coords_3d[:, 1],
            z=coords_3d[:, 2],
            mode='markers',
            text=hover_texts,
            marker=dict(size=marker_size, color='steelblue'),
            hovertemplate='<b>%{text}</b><extra></extra>',
        ))

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title='Component 1',
            yaxis_title='Component 2',
            zaxis_title='Component 3',
        ),
        showlegend=(labels is not None),
        height=600,
    )

    return fig


def compute_clusters(embeddings: np.ndarray, n_clusters: int = 5, method: str = "kmeans") -> np.ndarray:
    """
    Compute cluster labels for embeddings.

    Args:
        embeddings: Array of shape [N, D]
        n_clusters: Number of clusters (for kmeans)
        method: Clustering method ('kmeans' or 'dbscan')

    Returns:
        labels: Array of cluster labels
    """
    if method == "kmeans":
        from sklearn.cluster import KMeans  # type: ignore
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)
    elif method == "dbscan":
        from sklearn.cluster import DBSCAN  # type: ignore
        dbscan = DBSCAN(eps=0.5, min_samples=5)
        labels = dbscan.fit_predict(embeddings)
    else:
        raise ValueError(f"Unknown clustering method: {method}")

    return labels
