"""
Ollama integration for cluster analysis chat.
"""
import base64
import json
from pathlib import Path
from typing import List, Dict, Optional
import requests
from PIL import Image


OLLAMA_API_URL = "http://localhost:11434"
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
CONFIG_FILE = Path(__file__).parent / ".openrouter_config.json"


def load_openrouter_key() -> Optional[str]:
    """Load OpenRouter API key from config file."""
    try:
        if CONFIG_FILE.exists():
            with open(CONFIG_FILE, "r") as f:
                config = json.load(f)
                return config.get("api_key")
    except Exception:
        pass
    return None


def save_openrouter_key(api_key: str) -> bool:
    """Save OpenRouter API key to config file."""
    try:
        config = {"api_key": api_key}
        with open(CONFIG_FILE, "w") as f:
            json.dump(config, f)
        return True
    except Exception:
        return False


def get_available_models() -> Dict[str, List[str]]:
    """
    Get list of available local and external models.

    Returns:
        Dict with 'local' and 'external' model lists
    """
    # Get local Ollama models
    local_models = []
    try:
        response = requests.get(f"{OLLAMA_API_URL}/api/tags", timeout=5)
        if response.status_code == 200:
            data = response.json()
            # Filter out embedding-only models
            exclude_keywords = ["embed", "embedding"]
            for model in data.get("models", []):
                model_name = model["name"]
                if not any(keyword in model_name.lower() for keyword in exclude_keywords):
                    local_models.append(model_name)
    except Exception:
        pass

    # External API models (via OpenRouter)
    # Format: "Display Name [openrouter/model-id]"
    # Using exact OpenRouter model names
    external_models = [
        # Image Generation Models (can generate annotated diagrams)
        "🎨 Google: Gemini 2.5 Flash Image Preview [google/gemini-2.5-flash-image-preview]",
        "🎨 Google: Gemini 2.5 Flash Image Nano Banana [google/gemini-2.5-flash-image]",

        # GPT-5 series (vision + reasoning)
        "OpenAI: GPT-5 Mini [openai/gpt-5-mini]",
        "OpenAI: GPT-5 Mini Online [openai/gpt-5-mini:online]",
        "OpenAI: GPT-5 [openai/gpt-5-2025-08-07]",

        # Claude 4.x series (best for detailed analysis)
        "Anthropic: Claude 4.5 Sonnet [anthropic/claude-4.5-sonnet-20250929]",
        "Anthropic: Claude 4 Sonnet [anthropic/claude-4-sonnet-20250522]",

        # GPT-4 series
        "OpenAI: GPT-4o [openai/gpt-4o]",
        "OpenAI: GPT-4o Mini [openai/gpt-4o-mini]",

        # Other top models
        "X.AI: Grok Code Fast [x-ai/grok-code-fast-1]",
        "Google: Gemini 2.0 Flash Thinking [google/gemini-2.0-flash-thinking-exp]",
        "Google: Gemini 1.5 Pro [google/gemini-1.5-pro]",
        "Meta: Llama 4 Maverick 400B [meta-llama/llama-4-maverick-400b]",
        "Mistral: Mistral Small 3.1 [mistralai/mistral-small-3.1]",

        # Claude 3.x series
        "Anthropic: Claude 3.5 Sonnet [anthropic/claude-3.5-sonnet]",
        "Anthropic: Claude 3 Opus [anthropic/claude-3-opus]",
    ]

    return {
        "local": local_models,
        "external": external_models
    }


def encode_image_for_ollama(image_path: Path, max_size: int = 512) -> str:
    """
    Encode image as base64 for Ollama vision models.

    Args:
        image_path: Path to image
        max_size: Maximum dimension

    Returns:
        Base64 encoded string
    """
    try:
        with Image.open(image_path) as im:
            im = im.convert("RGB")
            im.thumbnail((max_size, max_size), Image.LANCZOS)

            # Save to bytes
            from io import BytesIO
            buf = BytesIO()
            im.save(buf, format="JPEG", quality=85)
            encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
            return encoded
    except Exception:
        return ""


def build_cluster_context(
    mint_name: str,
    reduction_method: str,
    n_clusters: int,
    cluster_sizes: List[int],
    cluster_images: Dict[int, List[Path]],
    total_coins: int,
    include_images: bool = True,
    images_per_cluster: int = 3,
) -> str:
    """
    Build context description for the LLM.

    Args:
        mint_name: Name of the mint
        reduction_method: PCA, t-SNE, or UMAP
        n_clusters: Number of clusters
        cluster_sizes: List of sizes for each cluster
        cluster_images: Dict mapping cluster ID to list of image paths
        total_coins: Total number of coins analyzed
        include_images: Whether to include image references
        images_per_cluster: Number of images sent per cluster

    Returns:
        Context string for the LLM
    """
    context = f"""# Coin Cluster Analysis: {mint_name}

## Analysis Overview
- **Mint**: {mint_name}
- **Total coins analyzed**: {total_coins}
- **Clustering method**: CLIP embeddings + {reduction_method} dimensionality reduction + K-means
- **Number of clusters**: {n_clusters}

## Technical Details
1. **Visual Feature Extraction**: Each coin image was processed through CLIP (Contrastive Language-Image Pre-training) ViT-B/32 model to extract 512-dimensional semantic embeddings
2. **Dimensionality Reduction**: {reduction_method} was applied to reduce embeddings to 2D/3D space for visualization
3. **Clustering**: K-means algorithm partitioned the embeddings into {n_clusters} distinct groups based on visual similarity

## Cluster Distribution
"""

    for cluster_id in range(n_clusters):
        size = cluster_sizes[cluster_id] if cluster_id < len(cluster_sizes) else 0
        percentage = (size / total_coins * 100) if total_coins > 0 else 0
        context += f"- **Cluster {cluster_id}**: {size} coins ({percentage:.1f}%)\n"

    if include_images:
        total_images = sum(len(imgs) for imgs in cluster_images.values())
        context += f"\n## Images Provided\n"
        context += f"You have been provided with **{total_images} coin images** total.\n"
        context += f"For each cluster, you receive up to {images_per_cluster} representative images.\n\n"
        context += "**Image order (as they appear in your vision input):**\n"

        img_counter = 1
        for cluster_id in sorted(cluster_images.keys()):
            imgs = cluster_images[cluster_id]
            context += f"- **Cluster {cluster_id}**: Images {img_counter}-{img_counter + len(imgs) - 1} ({len(imgs)} images)\n"
            for i, img_path in enumerate(imgs):
                context += f"  - Image {img_counter}: `{img_path.name}`\n"
                img_counter += 1

    context += """
## Your Role
You are an expert numismatist and computer vision specialist. You have access to actual coin images from each cluster.

**Analyze the images and help the user understand:**
- Visual similarities within clusters (iconography, deity types, coin denominations, artistic styles, obverse/reverse designs)
- Differences between clusters
- Potential historical or typological significance of the groupings
- Quality and coherence of the clustering

**Be specific about what you see:** describe obverse and reverse motifs, portraits, deities, symbols, legends, edge devices, condition, patina, etc. Reference images by their cluster and image number when making observations.

**For image generation models:** If asked to create diagrams or illustrations:
- Generate clear, professional annotated diagrams showing coin anatomy (obverse, reverse, die axis, etc.)
- Create visual comparisons highlighting differences between coin types
- Illustrate manufacturing techniques (die striking, casting, etc.)
- Show iconographic elements with labels
- Use arrows, labels, and clear annotations to explain concepts
"""

    return context


def chat_with_model(
    model: str,
    messages: List[Dict[str, str]],
    images: Optional[List[str]] = None,
    api_key: Optional[str] = None,
) -> Dict[str, any]:
    """
    Send a chat request to local Ollama or external OpenRouter API.

    Args:
        model: Model name (e.g., 'llava:13b' or 'GPT-4o [openai/gpt-4o]')
        messages: List of message dicts with 'role' and 'content'
        images: Optional list of base64-encoded images for vision models
        api_key: OpenRouter API key for external models

    Returns:
        Dict with 'text' (response text) and 'images' (list of base64 strings for generated images)
    """
    # Check if it's an external model (has brackets)
    if "[" in model and "]" in model:
        # External OpenRouter model
        # Extract model ID from brackets: "Display Name [model-id]" -> "model-id"
        model_id = model.split("[")[1].split("]")[0].strip()
        return chat_with_openrouter(model_id, messages, images, api_key)
    else:
        # Local Ollama model - returns text only
        text_response = chat_with_ollama(model, messages, images)
        return {"text": text_response, "images": []}


def chat_with_ollama(
    model: str,
    messages: List[Dict[str, str]],
    images: Optional[List[str]] = None,
) -> str:
    """Send chat request to local Ollama."""
    try:
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
        }

        if images:
            payload["images"] = images

        response = requests.post(
            f"{OLLAMA_API_URL}/api/chat",
            json=payload,
            timeout=120,
        )

        if response.status_code == 200:
            data = response.json()
            return data.get("message", {}).get("content", "")
        else:
            return f"Error: {response.status_code} - {response.text}"
    except Exception as e:
        return f"Error communicating with Ollama: {str(e)}"


def chat_with_openrouter(
    model: str,
    messages: List[Dict[str, str]],
    images: Optional[List[str]] = None,
    api_key: Optional[str] = None,
) -> Dict[str, any]:
    """
    Send chat request to OpenRouter API.

    Returns:
        Dict with 'text' and optionally 'images' (list of base64 strings)
    """
    if not api_key:
        return {"text": "⚠️ OpenRouter API key required. Please configure it in the settings.", "images": []}

    try:
        # Format messages for OpenRouter (OpenAI-compatible format)
        formatted_messages = []

        for msg in messages:
            formatted_messages.append({
                "role": msg["role"],
                "content": msg["content"]
            })

        # Add images to the last user message if provided
        if images and len(images) > 0:
            # Find last user message (should be the current one)
            for i in range(len(formatted_messages) - 1, -1, -1):
                if formatted_messages[i]["role"] == "user":
                    # Build multipart content with text + images
                    content_parts = [{"type": "text", "text": formatted_messages[i]["content"]}]

                    # Add all images (limit to 20 for API constraints)
                    for img in images[:20]:
                        content_parts.append({
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{img}",
                                "detail": "auto"  # Let the model decide detail level
                            }
                        })

                    formatted_messages[i]["content"] = content_parts
                    break

        # Make request to OpenRouter
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://localhost:8501",  # Optional: for rankings
            "X-Title": "Coin Cluster Analysis",  # Optional: for rankings
        }

        payload = {
            "model": model,
            "messages": formatted_messages,
        }

        # Enable image generation for compatible models
        if is_image_generation_model(model):
            payload["modalities"] = ["image", "text"]
            # Also try setting response format
            # Some models may need additional hints
            print(f"[DEBUG] Enabling image generation for model: {model}")
            print(f"[DEBUG] Payload modalities: {payload.get('modalities')}")

        response = requests.post(
            OPENROUTER_API_URL,
            headers=headers,
            json=payload,
            timeout=120,
        )

        print(f"[DEBUG] Response status: {response.status_code}")
        print(f"[DEBUG] Response headers: {dict(response.headers)}")

        if response.status_code == 200:
            data = response.json()
            result = {"text": "", "images": []}

            message = data["choices"][0]["message"]
            content = message.get("content", "")

            # Handle different content formats
            if isinstance(content, str):
                # Simple string response
                result["text"] = content
            elif isinstance(content, list):
                # Multipart content (text + images)
                text_parts = []
                for part in content:
                    if isinstance(part, dict):
                        if part.get("type") == "text":
                            text_parts.append(part.get("text", ""))
                        elif part.get("type") == "image":
                            # Extract image data
                            img_data = part.get("image", "")
                            if img_data and "base64," in img_data:
                                base64_img = img_data.split("base64,")[1]
                                result["images"].append(base64_img)
                result["text"] = "\n".join(text_parts)

            # Also check message.images field (OpenRouter format)
            if "images" in message and isinstance(message["images"], list):
                for img_item in message["images"]:
                    if isinstance(img_item, dict):
                        # Handle {"image_url": {"url": "data:image/..."}} format
                        if "image_url" in img_item:
                            img_url = img_item["image_url"].get("url", "")
                            if img_url and "base64," in img_url:
                                base64_img = img_url.split("base64,")[1]
                                result["images"].append(base64_img)
                    elif isinstance(img_item, str) and "base64," in img_item:
                        # Handle direct base64 string format
                        base64_img = img_item.split("base64,")[1]
                        result["images"].append(base64_img)

            # Check top-level images field
            if "images" in data:
                for img_data in data.get("images", []):
                    if isinstance(img_data, str) and "base64," in img_data:
                        base64_img = img_data.split("base64,")[1]
                        result["images"].append(base64_img)

            # Debug logging
            if is_image_generation_model(model):
                print(f"[DEBUG] Message content type: {type(content)}")
                print(f"[DEBUG] Message keys: {message.keys()}")
                if "images" in message:
                    print(f"[DEBUG] Message images structure: {type(message['images'])}")
                    if message['images']:
                        print(f"[DEBUG] First image item type: {type(message['images'][0])}")
                        if isinstance(message['images'][0], dict):
                            print(f"[DEBUG] First image item keys: {message['images'][0].keys()}")

                if len(result["images"]) == 0:
                    print(f"[DEBUG] Full response data: {json.dumps(data, indent=2)}")
                    result["text"] += f"\n\n*[Debug: Image generation model used, but no images in response. Check terminal for full response.]*"
                else:
                    print(f"[DEBUG] Successfully extracted {len(result['images'])} image(s)")

            return result
        else:
            error_msg = response.text
            try:
                error_data = response.json()
                error_msg = error_data.get("error", {}).get("message", error_msg)
            except:
                pass
            return {"text": f"❌ OpenRouter API error ({response.status_code}): {error_msg}", "images": []}
    except Exception as e:
        return {"text": f"❌ Error communicating with OpenRouter: {str(e)}", "images": []}


def is_vision_model(model_name: str) -> bool:
    """
    Check if a model supports vision input.

    Args:
        model_name: Name of the model

    Returns:
        True if it's a vision model
    """
    # Local vision models
    vision_keywords = ["llava", "vision", "bakllava", "moondream"]

    # External vision models (2025 update)
    external_vision = [
        "gpt-5",
        "gpt-4o",
        "gpt-4-turbo",
        "claude-4.5",
        "claude-4",
        "claude-3",
        "gemini-1.5",
        "gemini-2.0",
        "gemini-2.5",
        "llama-4"
    ]

    model_lower = model_name.lower()

    # Check local models
    if any(keyword in model_lower for keyword in vision_keywords):
        return True

    # Check external models
    if any(keyword in model_lower for keyword in external_vision):
        return True

    return False


def is_image_generation_model(model_name: str) -> bool:
    """
    Check if a model supports image generation output.

    Args:
        model_name: Name of the model

    Returns:
        True if it's an image generation model
    """
    model_lower = model_name.lower()

    # Image generation models
    image_gen_keywords = [
        "gemini-2.5-flash-image",
        "dalle",
        "flux",
        "stable-diffusion",
        "imagen"
    ]

    return any(keyword in model_lower for keyword in image_gen_keywords)


def get_cluster_representative_images(
    cluster_labels: "np.ndarray",
    image_paths: List[Path],
    n_per_cluster: int = 3,
) -> Dict[int, List[Path]]:
    """
    Get representative images from each cluster.

    Args:
        cluster_labels: Array of cluster assignments
        image_paths: List of image paths
        n_per_cluster: Number of images to get per cluster (default 3)

    Returns:
        Dict mapping cluster ID to list of representative image paths
    """
    import numpy as np

    cluster_images: Dict[int, List[Path]] = {}

    for cluster_id in np.unique(cluster_labels):
        indices = np.where(cluster_labels == cluster_id)[0]
        # Get up to n images from this cluster
        selected_paths = [image_paths[i] for i in indices[:n_per_cluster]]
        cluster_images[cluster_id] = selected_paths

    return cluster_images
