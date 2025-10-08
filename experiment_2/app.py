import os
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import streamlit as st
try:
    import folium  # type: ignore
    from streamlit_folium import st_folium  # type: ignore
    FOLIUM_AVAILABLE = True
except Exception:
    FOLIUM_AVAILABLE = False
import numpy as np
from PIL import Image
from averaging import METHOD_TO_FUNC, SUPPORTED_METHODS, get_precomputed_path, save_precomputed_image
import base64
from io import BytesIO
import embedding_viz


# --- Paths ---
WORKSPACE_ROOT = Path("/Users/batikanorpava/Documents/other_development/2025-10-07-culture-hackathon-berlin-stabi")
CN_DATASET_DIR = WORKSPACE_ROOT / "CN_dataset_v1"
MINTS_DIR = CN_DATASET_DIR / "dataset_mints"
SOURCES_CSV = CN_DATASET_DIR / "sources.csv"
MARKER_ICON_CACHE = WORKSPACE_ROOT / "experiment_2" / ".marker_icons"


# --- Utilities ---
@st.cache_data(show_spinner=False)
def load_sources_map(csv_path: Path) -> Dict[str, str]:
    if not csv_path.exists():
        return {}
    # CSV is two columns: filename, url (no header)
    df = pd.read_csv(csv_path, header=None, names=["filename", "url"], dtype=str)
    df = df.dropna(subset=["filename", "url"])
    # Some filenames may repeat; prefer first occurrence
    mapping = {}
    for filename, url in zip(df["filename"], df["url"]):
        if filename not in mapping:
            mapping[filename] = url
    return mapping


@st.cache_data(show_spinner=False)
def scan_mints(mints_dir: Path) -> Dict[str, List[Path]]:
    index: Dict[str, List[Path]] = {}
    if not mints_dir.exists():
        return index
    for entry in sorted(mints_dir.iterdir()):
        if entry.is_dir():
            images = [p for p in sorted(entry.glob("*.jpg"))]
            if images:
                index[entry.name] = images
    return index


# Hardcoded coordinates for at least the highlighted mints (extendable)
MINT_COORDS: Dict[str, Tuple[float, float]] = {
    # Thrace/Asia Minor region approximations
    "Abdera": (40.98, 24.99),
    "Abydos": (40.24, 26.38),
    "Aigospotamoi": (40.34, 26.66),
    "Ainos": (40.69, 26.13),
    "Alexandria Troas": (39.78, 26.17),
    "Anchialos": (42.56, 27.52),
    "Antandros": (39.59, 26.87),
    "Apollonia Pontike": (42.42, 27.70),
    "Assos": (39.49, 26.33),
    "Byzantion": (41.01, 28.97),
    "Chersonesus Thracica": (44.58, 33.44),
    "Dardanos": (40.10, 26.35),
    "Deultum": (42.52, 26.57),
    "Dionysopolis": (43.41, 28.17),
    "Gambrion": (39.56, 27.33),
    "Gargara": (39.55, 26.47),
    "Hadrianopolis": (41.68, 26.56),
    "Ilion": (39.96, 26.24),
    "Imbros": (40.20, 25.83),
    "Istros": (44.55, 27.95),
    "Kallatis": (43.80, 28.58),
    "Kardia": (40.34, 26.70),
    "Kyzikos": (40.39, 27.87),
    "Lampsakos": (40.34, 26.69),
    "Lysimacheia": (40.41, 26.68),
    "Maroneia": (40.97, 25.58),
    "Mesembria": (42.66, 27.73),
    "Odessos": (43.21, 27.92),
    "Parion": (40.42, 26.56),
    "Pergamon": (39.12, 27.18),
    "Perinthos": (40.98, 27.90),
    "Philippopolis": (42.14, 24.75),
    "Pitane": (39.03, 26.89),
    "Selymbria": (41.05, 28.37),
    "Sestos": (40.21, 26.38),
    "Skepsis": (39.67, 26.43),
    "Tenedos": (39.83, 26.07),
    "Thasos": (40.78, 24.71),
    "Tomis": (44.17, 28.65),
    "Traianopolis": (40.85, 26.53),
}


def build_map_dataframe(mint_index: Dict[str, List[Path]]):
    rows = []
    for mint, images in mint_index.items():
        coords = MINT_COORDS.get(mint)
        if not coords:
            continue
        lat, lon = coords
        rows.append({"mint": mint, "lat": lat, "lon": lon, "num_images": len(images)})
    if not rows:
        return pd.DataFrame(columns=["mint", "lat", "lon", "num_images"])
    return pd.DataFrame(rows)


def render_gallery(mint: str, images: List[Path], src_map: Dict[str, str]):
    st.subheader(mint)
    cols = st.columns(3)
    for i, img_path in enumerate(images):
        filename = img_path.name
        url = src_map.get(filename)
        with cols[i % 3]:
            img_to_show = load_image_for_display(img_path, st.session_state.get("trim_borders", False))
            st.image(img_to_show, use_container_width=True)
            st.caption(filename)
            if url:
                st.markdown(f"[More details]({url})")


def trim_borders(img: Image.Image, bg_threshold: int = 8, mode: str = "auto") -> Image.Image:
    # Robust border trimming optimized for near-black or near-white frames
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    h, w, _ = arr.shape
    if h < 4 or w < 4:
        return img

    # Determine expected background color
    if mode == "auto":
        frame = np.concatenate([
            arr[:2, :, :].reshape(-1, 3),
            arr[-2:, :, :].reshape(-1, 3),
            arr[:, :2, :].reshape(-1, 3),
            arr[:, -2:, :].reshape(-1, 3),
        ], axis=0)
        mode_use = "black" if frame.mean() < 128 else "white"
    else:
        mode_use = mode

    if mode_use == "black":
        # Pixels with all channels <= threshold considered background
        bg_mask = (arr.max(axis=2) <= bg_threshold)
    else:
        # Pixels with all channels >= 255-threshold considered background
        bg_mask = (arr.min(axis=2) >= 255 - bg_threshold)

    content_mask = ~bg_mask
    ys, xs = np.where(content_mask)
    if len(xs) == 0 or len(ys) == 0:
        return img
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    if (y1 - y0) < 4 or (x1 - x0) < 4:
        return img
    return Image.fromarray(arr[y0:y1 + 1, x0:x1 + 1, :])


def load_image_for_display(path: Path, do_trim: bool) -> Image.Image:
    im = Image.open(path).convert("RGB")
    if not do_trim:
        return im
    return trim_borders(im, bg_threshold=8, mode="auto")


def build_marker_icon(method: str, mint_name: str, base_image_path: Path) -> Path | None:
    try:
        do_trim = st.session_state.get("trim_borders", False)
        size = int(st.session_state.get("marker_size", 32))
        MARKER_ICON_CACHE.mkdir(parents=True, exist_ok=True)
        variant = f"trim-{int(do_trim)}_size-{size}"
        safe_mint = mint_name.replace("/", "_")
        out_path = MARKER_ICON_CACHE / f"{method}__{safe_mint}__{variant}.png"
        if out_path.exists():
            return out_path
        with Image.open(base_image_path) as im:
            im = im.convert("RGB")
            if do_trim:
                im = trim_borders(im, bg_threshold=8, mode="auto")
            # Pad to square to avoid stretching and keep aspect ratio
            w, h = im.size
            side = max(w, h)
            canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
            offset = ((side - w) // 2, (side - h) // 2)
            canvas.paste(im, offset)
            # Resize final square to target marker size
            canvas = canvas.resize((size, size), Image.LANCZOS)
            canvas.save(out_path, format="PNG")
        return out_path
    except Exception:
        return None


def build_marker_preview_data_uri(base_image_path: Path) -> str | None:
    try:
        do_trim = st.session_state.get("trim_borders", False)
        hover_px = int(st.session_state.get("hover_size", 128))
        with Image.open(base_image_path) as im:
            im = im.convert("RGB")
            if do_trim:
                im = trim_borders(im, bg_threshold=8, mode="auto")
            im.thumbnail((hover_px, hover_px), Image.LANCZOS)
            buf = BytesIO()
            im.save(buf, format="PNG")
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/png;base64,{encoded}"
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def compute_average_image_mean(paths: List[Path], target_size: Tuple[int, int] = (256, 256)) -> Image.Image:
    if not paths:
        raise ValueError("No images provided")
    acc: np.ndarray | None = None
    count = 0
    for p in paths:
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                im = im.resize(target_size, Image.BILINEAR)
                arr = np.asarray(im, dtype=np.float32)
                if acc is None:
                    acc = np.zeros_like(arr, dtype=np.float32)
                acc += arr
                count += 1
        except Exception:
            continue
    if acc is None or count == 0:
        raise ValueError("Failed to load any images")
    acc /= float(count)
    acc = np.clip(acc, 0, 255).astype(np.uint8)
    return Image.fromarray(acc, mode="RGB")


def main():
    st.set_page_config(page_title="CN Mints Map", layout="wide")
    st.title("Corpus Nummorum - Mints Map Browser")

    with st.sidebar:
        st.markdown("Select a mint from the map or dropdown to view its coins.")
        max_per_mint = st.number_input("Max images per mint", min_value=5, max_value=200, value=30, step=5)
        trim = st.checkbox("Trim uniform borders in images", value=st.session_state.get("trim_borders", False), help="Removes uniform black/white borders around images for a cleaner gallery and previews.")
        st.session_state["trim_borders"] = trim

        marker_size = st.slider("Marker icon size", 16, 96, value=int(st.session_state.get("marker_size", 32)))
        hover_size = st.slider("Hover preview size", 64, 256, value=int(st.session_state.get("hover_size", 128)))
        st.session_state["marker_size"] = marker_size
        st.session_state["hover_size"] = hover_size

        st.markdown("---")
        st.markdown("### Embedding Visualization")
        show_embedding_viz = st.checkbox("Show embedding clusters", value=st.session_state.get("show_embedding_viz", False), help="Visualize coins using CLIP embeddings and dimensionality reduction")
        st.session_state["show_embedding_viz"] = show_embedding_viz

        if show_embedding_viz:
            reduction_method = st.selectbox(
                "Reduction method",
                options=["PCA", "t-SNE", "UMAP"],
                index=0,
                help="PCA is fastest, UMAP often gives best separation, t-SNE is between them"
            )
            st.session_state["reduction_method"] = reduction_method

            max_coins_viz = st.number_input(
                "Max coins to visualize",
                min_value=10,
                max_value=1000,
                value=st.session_state.get("max_coins_viz", 200),
                step=10,
                help="Limit number of coins for faster computation"
            )
            st.session_state["max_coins_viz"] = max_coins_viz

            show_images_on_plot = st.checkbox(
                "Show images on 2D plot",
                value=st.session_state.get("show_images_on_plot", False),
                help="Display actual coin images instead of dots on 2D scatter plot (may be slow with many coins)"
            )
            st.session_state["show_images_on_plot"] = show_images_on_plot

            enable_clustering = st.checkbox(
                "Color by clusters",
                value=st.session_state.get("enable_clustering", False),
                help="Apply k-means clustering and color points by cluster"
            )
            st.session_state["enable_clustering"] = enable_clustering

            if enable_clustering:
                n_clusters = st.slider(
                    "Number of clusters",
                    min_value=2,
                    max_value=10,
                    value=st.session_state.get("n_clusters", 5),
                    help="Number of clusters for k-means"
                )
                st.session_state["n_clusters"] = n_clusters

        st.markdown("---")
        st.markdown("### Compute all averages using")
        if st.button("Pixel mean", use_container_width=True):
            st.session_state["compute_all_method"] = "pixel_mean"
        if st.button("Pixel median", use_container_width=True):
            st.session_state["compute_all_method"] = "pixel_median"
        if st.button("CLIP prototype", use_container_width=True):
            st.session_state["compute_all_method"] = "clip_prototype"
        if st.button("NMF parts", use_container_width=True):
            st.session_state["compute_all_method"] = "nmf_parts"

        method_to_run = st.session_state.get("compute_all_method")
        if method_to_run:
            with st.status(f"Computing {method_to_run} for all mints...", expanded=True) as status:
                import itertools
                progress = st.progress(0)
                mint_index = scan_mints(MINTS_DIR)
                total = len(mint_index)
                done = 0
                for mint_name, paths in mint_index.items():
                    out_path = get_precomputed_path(method_to_run, mint_name)
                    if out_path.exists():
                        done += 1
                        progress.progress(done / total)
                        continue
                    try:
                        img = METHOD_TO_FUNC[method_to_run](paths, (256, 256))
                        save_precomputed_image(method_to_run, mint_name, img)
                    except Exception as e:
                        st.write(f"{mint_name}: {e}")
                    done += 1
                    progress.progress(done / total)
                status.update(state="complete", label=f"Finished {method_to_run} for {total} mints")
                st.session_state["compute_all_method"] = None

    source_map = load_sources_map(SOURCES_CSV)
    mint_index = scan_mints(MINTS_DIR)

    # Build map data
    df_map = build_map_dataframe(mint_index)

    # Interactive map via Folium (click to select), with fallback
    selected_mint: str = st.session_state.get("selected_mint", "")
    # Map marker mode toggle
    marker_mode = "circles"
    with st.sidebar:
        marker_mode = st.selectbox("Map markers", options=["circles", "pixel_mean", "pixel_median", "clip_prototype", "nmf_parts"], help="Choose how mint markers are rendered on the map. If a precomputed image exists for a method, it will be shown as the marker icon; otherwise a blue circle is used.")

    if FOLIUM_AVAILABLE and not df_map.empty:
        avg_lat = float(df_map["lat"].mean())
        avg_lon = float(df_map["lon"].mean())
        m = folium.Map(location=[avg_lat, avg_lon], zoom_start=6, control_scale=True)
        for _, row in df_map.iterrows():
            mint_name = row["mint"]
            lat = float(row["lat"])
            lon = float(row["lon"])
            if marker_mode == "circles":
                folium.CircleMarker(
                    location=[lat, lon],
                    radius=6,
                    color="#1976d2",
                    weight=2,
                    fill=True,
                    fill_color="#1976d2",
                    fill_opacity=0.9,
                    tooltip=mint_name,
                    popup=mint_name,
                ).add_to(m)
            else:
                # Try to use precomputed image for the chosen method as a marker icon
                img_path = get_precomputed_path(marker_mode, mint_name)
                if img_path.exists():
                    icon_path = build_marker_icon(marker_mode, mint_name, img_path)
                    preview_uri = build_marker_preview_data_uri(img_path)
                    if icon_path and Path(icon_path).exists():
                        icon = folium.features.CustomIcon(str(icon_path), icon_size=(int(st.session_state.get("marker_size", 32)), int(st.session_state.get("marker_size", 32))))
                        # Use inline data URI for robust preview across environments
                        hover_px = int(st.session_state.get("hover_size", 128))
                        if preview_uri:
                            tooltip_html = f"<div style='text-align:center'><b>{mint_name}</b><br><img src=\"{preview_uri}\" width=\"{hover_px}\"/></div>"
                        else:
                            tooltip_html = f"<div style='text-align:center'><b>{mint_name}</b></div>"
                        folium.Marker([lat, lon], tooltip=folium.Tooltip(tooltip_html, sticky=False), popup=mint_name, icon=icon).add_to(m)
                    else:
                        folium.CircleMarker(
                            location=[lat, lon],
                            radius=6,
                            color="#1976d2",
                            weight=2,
                            fill=True,
                            fill_color="#1976d2",
                            fill_opacity=0.9,
                            tooltip=mint_name,
                            popup=mint_name,
                        ).add_to(m)
                else:
                    folium.CircleMarker(
                        location=[lat, lon],
                        radius=6,
                        color="#1976d2",
                        weight=2,
                        fill=True,
                        fill_color="#1976d2",
                        fill_opacity=0.9,
                        tooltip=mint_name,
                        popup=mint_name,
                    ).add_to(m)
        map_state = st_folium(m, width=None, height=500)
        clicked_popup = (map_state or {}).get("last_object_clicked_popup")
        if clicked_popup and isinstance(clicked_popup, str) and clicked_popup in mint_index:
            selected_mint = clicked_popup
            st.session_state["selected_mint"] = selected_mint
    else:
        st.map(df_map[["lat", "lon"]], use_container_width=True)

    # Selection UI (fallback/override)
    selectable_mints = sorted([m for m in mint_index.keys() if m in MINT_COORDS])
    selected_mint = st.selectbox("Choose a mint", options=selectable_mints, index=(selectable_mints.index(selected_mint) if selected_mint in selectable_mints else 0))

    if selected_mint:
        images = mint_index.get(selected_mint, [])[: int(max_per_mint)]
        render_gallery(selected_mint, images, source_map)

        st.divider()
        st.subheader("Aggregate images for this mint")
        # Prefer precomputed images when available
        precomputed_root = WORKSPACE_ROOT / "experiment_2" / "precomputed_averages"
        cols = st.columns(4)

        # Show pixel mean
        with cols[0]:
            st.caption("pixel_mean — per-pixel average (fast)")
            st.markdown("This method resizes each image to a fixed resolution and computes the arithmetic mean for every pixel in RGB space. It is simple and fast, producing a smooth composite that reflects common visual features across the set.")
            precomputed_path = precomputed_root / "pixel_mean" / f"{selected_mint}.jpg"
            if precomputed_path.exists():
                img_to_show = load_image_for_display(precomputed_path, st.session_state.get("trim_borders", False))
                st.image(img_to_show, caption="precomputed pixel_mean", use_container_width=True)
            else:
                try:
                    if st.button("Compute now (pixel_mean)"):
                        avg_img = METHOD_TO_FUNC["pixel_mean"](images, (256, 256))
                        img_to_show = trim_borders(avg_img) if st.session_state.get("trim_borders", False) else avg_img
                        st.image(img_to_show, caption="computed pixel_mean", use_container_width=True)
                        try:
                            save_precomputed_image("pixel_mean", selected_mint, avg_img)
                            st.success("Saved precomputed pixel_mean for this mint.")
                        except Exception:
                            pass
                except Exception as e:
                    st.warning(f"pixel_mean failed: {e}")

        # Show pixel median (more robust)
        with cols[1]:
            st.caption("pixel_median — per-pixel median (robust)")
            st.markdown("This method resizes images and computes the median value per pixel across the stack. The median is robust to outliers and reduces the influence of atypical images compared to the mean.")
            precomputed_path = precomputed_root / "pixel_median" / f"{selected_mint}.jpg"
            if precomputed_path.exists():
                img_to_show = load_image_for_display(precomputed_path, st.session_state.get("trim_borders", False))
                st.image(img_to_show, caption="precomputed pixel_median", use_container_width=True)
            else:
                try:
                    if st.button("Compute now (pixel_median)"):
                        avg_img = METHOD_TO_FUNC["pixel_median"](images, (256, 256))
                        img_to_show = trim_borders(avg_img) if st.session_state.get("trim_borders", False) else avg_img
                        st.image(img_to_show, caption="computed pixel_median", use_container_width=True)
                        try:
                            save_precomputed_image("pixel_median", selected_mint, avg_img)
                            st.success("Saved precomputed pixel_median for this mint.")
                        except Exception:
                            pass
                except Exception as e:
                    st.warning(f"pixel_median failed: {e}")

        # Show CLIP prototype (representative real image)
        with cols[2]:
            st.caption("clip_prototype — representative existing image via CLIP similarity")
            st.markdown("This method computes CLIP embeddings for all images, averages the embeddings, and selects the existing image whose embedding is closest to the mean. It yields a realistic, high-fidelity representative without generative decoding.")
            precomputed_path = precomputed_root / "clip_prototype" / f"{selected_mint}.jpg"
            if precomputed_path.exists():
                img_to_show = load_image_for_display(precomputed_path, st.session_state.get("trim_borders", False))
                st.image(img_to_show, caption="precomputed clip_prototype", use_container_width=True)
            else:
                try:
                    if st.button("Compute now (clip_prototype)"):
                        avg_img = METHOD_TO_FUNC["clip_prototype"](images, (256, 256))
                        img_to_show = trim_borders(avg_img) if st.session_state.get("trim_borders", False) else avg_img
                        st.image(img_to_show, caption="computed clip_prototype", use_container_width=True)
                        try:
                            save_precomputed_image("clip_prototype", selected_mint, avg_img)
                            st.success("Saved precomputed clip_prototype for this mint.")
                        except Exception:
                            pass
                except Exception as e:
                    st.warning(f"clip_prototype failed (install requirements?): {e}")

        # Show NMF parts reconstruction (synthetic, low-blur)
        with cols[3]:
            st.caption("nmf_parts — synthetic mean via non-negative parts")
            st.markdown("Learns additive parts across the image set using Non‑negative Matrix Factorization and renders the mean activation. Produces a coherent, low‑blur representative that does not necessarily exist in the data.")
            precomputed_path = precomputed_root / "nmf_parts" / f"{selected_mint}.jpg"
            if precomputed_path.exists():
                img_to_show = load_image_for_display(precomputed_path, st.session_state.get("trim_borders", False))
                st.image(img_to_show, caption="precomputed nmf_parts", use_container_width=True)
            else:
                try:
                    if st.button("Compute now (nmf_parts)"):
                        # scikit-learn dependency required; handled inside averaging
                        avg_img = METHOD_TO_FUNC["nmf_parts"](images, (256, 256))
                        img_to_show = trim_borders(avg_img) if st.session_state.get("trim_borders", False) else avg_img
                        st.image(img_to_show, caption="computed nmf_parts", use_container_width=True)
                        try:
                            save_precomputed_image("nmf_parts", selected_mint, avg_img)
                            st.success("Saved precomputed nmf_parts for this mint.")
                        except Exception:
                            pass
                except Exception as e:
                    st.warning(f"nmf_parts failed (install requirements?): {e}")

        with st.expander("Advanced methods (planned)"):
            st.markdown("- CLIP embedding mean + decoder (VAE) [offline]\n- SVD/PCA dominant components [offline]\n- Diffusion prior mean (concept mix) [offline]")

        # Embedding Visualization Section
        if st.session_state.get("show_embedding_viz", False):
            st.divider()
            st.subheader("Embedding-based Coin Clustering")
            st.markdown(f"Showing {selected_mint} coins in embedding space using **{st.session_state.get('reduction_method', 'PCA')}** dimensionality reduction.")

            # Explanation of the methodology
            with st.expander("ℹ️ How are embeddings computed?", expanded=False):
                reduction_method = st.session_state.get('reduction_method', 'PCA')

                st.markdown("""
                ### Embedding Computation Pipeline

                **1. Visual Feature Extraction with CLIP**
                - Each coin image is encoded using **CLIP (Contrastive Language-Image Pre-training)**, a neural network trained on 400M image-text pairs
                - CLIP's vision transformer (ViT-B/32) extracts a **512-dimensional embedding vector** that captures semantic visual features
                - These embeddings are **L2-normalized** to unit length, ensuring cosine similarity between vectors represents visual similarity
                - The model captures high-level visual concepts (shapes, textures, patterns) rather than raw pixels

                **2. Dimensionality Reduction**
                """)

                if reduction_method == "PCA":
                    st.markdown("""
                    **Principal Component Analysis (PCA)**
                    - Linear transformation that projects 512D embeddings to 2D/3D space
                    - Preserves **maximum variance** in the data while minimizing reconstruction error
                    - Fast and deterministic (same input always produces same output)
                    - Best for: Quick visualization, understanding overall data structure
                    - Limitation: Assumes linear relationships, may not capture complex manifold structure
                    """)
                elif reduction_method == "t-SNE":
                    st.markdown("""
                    **t-Distributed Stochastic Neighbor Embedding (t-SNE)**
                    - Non-linear dimensionality reduction optimized for visualization
                    - Preserves **local neighborhoods**: similar coins cluster together
                    - Uses Student's t-distribution in low-dimensional space to prevent crowding
                    - Perplexity parameter (automatically adjusted) balances local vs global structure
                    - Best for: Discovering tight clusters and local patterns
                    - Limitation: Non-deterministic, doesn't preserve global distances, slow for large datasets
                    """)
                elif reduction_method == "UMAP":
                    st.markdown("""
                    **Uniform Manifold Approximation and Projection (UMAP)**
                    - Modern non-linear reduction based on Riemannian geometry and algebraic topology
                    - Preserves both **local and global structure** better than t-SNE
                    - Constructs a fuzzy topological representation of the high-dimensional data
                    - Projects to low dimensions while maintaining manifold structure
                    - Best for: Balanced view of local clusters and global relationships
                    - Faster than t-SNE, more deterministic, better preservation of distances
                    """)

                st.markdown("""
                **3. Visual Interpretation**
                - **Distance**: Coins close together in the plot have similar visual features
                - **Clusters**: Groups of nearby coins share common visual characteristics (deity type, iconography, style)
                - **Outliers**: Isolated coins are visually distinct from the majority

                **4. Optional K-Means Clustering**
                - When enabled, applies k-means algorithm to partition embeddings into k distinct groups
                - Each coin is assigned to the cluster with the nearest centroid in embedding space
                - Colors in the visualization correspond to cluster membership
                """)

            try:
                # Get images for this mint (limited by max_coins_viz)
                max_coins = int(st.session_state.get("max_coins_viz", 200))
                viz_images = images[:max_coins]

                if len(viz_images) < 3:
                    st.warning("Need at least 3 coins for visualization.")
                else:
                    with st.spinner("Computing CLIP embeddings..."):
                        # Compute embeddings with caching
                        embeddings, valid_paths = embedding_viz.compute_clip_embeddings(
                            viz_images,
                            cache_key=f"{selected_mint}_{max_coins}",
                            force_recompute=False
                        )

                    st.success(f"Computed embeddings for {len(valid_paths)} coins")

                    # Get reduction method
                    reduction_method = st.session_state.get("reduction_method", "PCA")

                    # Compute 2D and 3D coordinates
                    with st.spinner(f"Reducing dimensions with {reduction_method}..."):
                        if reduction_method == "PCA":
                            coords_2d = embedding_viz.reduce_dimensions_pca(embeddings, n_components=2)
                            coords_3d = embedding_viz.reduce_dimensions_pca(embeddings, n_components=3)
                        elif reduction_method == "t-SNE":
                            coords_2d = embedding_viz.reduce_dimensions_tsne(embeddings, n_components=2)
                            coords_3d = embedding_viz.reduce_dimensions_tsne(embeddings, n_components=3)
                        elif reduction_method == "UMAP":
                            try:
                                coords_2d = embedding_viz.reduce_dimensions_umap(embeddings, n_components=2)
                                coords_3d = embedding_viz.reduce_dimensions_umap(embeddings, n_components=3)
                            except ImportError:
                                st.warning("UMAP not installed, falling back to PCA. Install with: pip install umap-learn")
                                coords_2d = embedding_viz.reduce_dimensions_pca(embeddings, n_components=2)
                                coords_3d = embedding_viz.reduce_dimensions_pca(embeddings, n_components=3)
                        else:
                            coords_2d = embedding_viz.reduce_dimensions_pca(embeddings, n_components=2)
                            coords_3d = embedding_viz.reduce_dimensions_pca(embeddings, n_components=3)

                    # Optional clustering
                    labels = None
                    if st.session_state.get("enable_clustering", False):
                        n_clusters = int(st.session_state.get("n_clusters", 5))
                        with st.spinner(f"Computing {n_clusters} clusters..."):
                            labels = embedding_viz.compute_clusters(embeddings, n_clusters=n_clusters, method="kmeans")

                    # Create visualizations
                    point_size = int(st.session_state.get("marker_size", 32)) // 4  # Scale down for scatter
                    trim = st.session_state.get("trim_borders", False)
                    hover_sz = int(st.session_state.get("hover_size", 128))
                    show_imgs = st.session_state.get("show_images_on_plot", False)

                    col1, col2 = st.columns(2)

                    with col1:
                        fig_2d = embedding_viz.create_scatter_plot_2d(
                            coords_2d,
                            valid_paths,
                            labels=labels,
                            point_size=point_size,
                            hover_image_size=hover_sz,
                            trim_borders=trim,
                            title=f"2D {reduction_method} Projection",
                            show_images=show_imgs
                        )
                        st.plotly_chart(fig_2d, use_container_width=True)

                    with col2:
                        fig_3d = embedding_viz.create_scatter_plot_3d(
                            coords_3d,
                            valid_paths,
                            labels=labels,
                            point_size=point_size,
                            hover_image_size=hover_sz,
                            trim_borders=trim,
                            title=f"3D {reduction_method} Projection",
                            show_images=show_imgs
                        )
                        st.plotly_chart(fig_3d, use_container_width=True)

                    if show_imgs:
                        st.info(f"💡 2D plot shows actual coin images. 3D uses larger dots. Hover shows filenames. Image size controlled by 'Hover preview size' slider (current: {int(st.session_state.get('hover_size', 128))}).")
                    else:
                        st.info(f"💡 Hover shows coin filenames. Enable 'Show images on 2D plot' to see actual images. Point size controlled by 'Marker icon size' slider (current: {int(st.session_state.get('marker_size', 32))}).")

                    # Display coins by cluster if clustering is enabled
                    if labels is not None:
                        st.markdown("### Coins by Cluster")
                        for cluster_id in sorted(np.unique(labels)):
                            cluster_indices = np.where(labels == cluster_id)[0]
                            with st.expander(f"Cluster {cluster_id} ({len(cluster_indices)} coins)", expanded=(cluster_id == 0)):
                                cols = st.columns(5)
                                for idx, point_idx in enumerate(cluster_indices[:10]):  # Show first 10 per cluster
                                    with cols[idx % 5]:
                                        img_to_show = load_image_for_display(valid_paths[point_idx], trim)
                                        st.image(img_to_show, caption=f"{point_idx}: {valid_paths[point_idx].name[:20]}...", use_container_width=True)
                    else:
                        # Show all images in grid
                        if st.checkbox("Show all coins in grid", value=False):
                            st.markdown("### All Coins in Embedding Order")
                            cols = st.columns(6)
                            for idx, path in enumerate(valid_paths[:30]):  # Show first 30
                                with cols[idx % 6]:
                                    img_to_show = load_image_for_display(path, trim)
                                    st.image(img_to_show, caption=f"{idx}: {path.name[:15]}...", use_container_width=True)

            except ImportError as e:
                st.error(f"Missing dependency: {e}")
                st.markdown("Install required packages:\n```bash\npip install plotly open-clip-torch torch scikit-learn\n# Optional: pip install umap-learn\n```")
            except Exception as e:
                st.error(f"Visualization failed: {e}")
                import traceback
                st.code(traceback.format_exc())


if __name__ == "__main__":
    main()


