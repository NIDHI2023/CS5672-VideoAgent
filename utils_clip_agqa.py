"""AGQA retrieval adapter for VideoAgent using aligned OpenCLIP ViT-B/32 features.

Image features come from data/agqa_clip_features.pkl: dict[video_id] -> (T, 512).
Text features are encoded on demand with the SAME ViT-B/32 checkpoint.
Call configure_clip() once after loading the OpenCLIP model in Colab.
"""

import os
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_clip_model = None
_clip_tokenizer = None
_features = None
_text_cache = {}
_cache_path = None


def configure_clip(model, tokenizer, feature_path="data/agqa_clip_features.pkl",
                   cache_path="data/cache_clip_agqa_vitb32.pkl"):
    global _clip_model, _clip_tokenizer, _features, _text_cache, _cache_path
    _clip_model = model.eval()
    _clip_tokenizer = tokenizer
    with open(feature_path, "rb") as f:
        _features = pickle.load(f)
    if not isinstance(_features, dict):
        raise TypeError("CLIP feature pickle must contain a video_id -> array dictionary")
    _cache_path = Path(cache_path)
    if _cache_path.exists():
        with open(_cache_path, "rb") as f:
            _text_cache = pickle.load(f)
    else:
        _text_cache = {}


def save_text_cache():
    """Persist text embeddings; independent of EgoSchema EVA caches."""
    if _cache_path is None:
        raise RuntimeError("Call configure_clip() first")
    _cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _cache_path.with_suffix(_cache_path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(_text_cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, _cache_path)


@torch.inference_mode()
def _encode_text(texts):
    missing = list(dict.fromkeys(t for t in texts if t not in _text_cache))
    if missing:
        if _clip_model is None:
            raise RuntimeError("Call configure_clip() before running retrieval")
        device = next(_clip_model.parameters()).device
        # Chunk input to avoid large memory allocations.
        for start in range(0, len(missing), 32):
            batch = missing[start:start + 32]
            tokens = _clip_tokenizer(batch).to(device)
            embeddings = F.normalize(_clip_model.encode_text(tokens).float(), dim=-1)
            for text, embedding in zip(batch, embeddings.cpu().numpy()):
                _text_cache[text] = embedding
        save_text_cache()
    return np.stack([_text_cache[t] for t in texts])


def frame_retrieval_seg_ego(descriptions, video_id, sample_idx):
    """Retrieve up to one unseen frame per proposed segment, 1-based indices."""
    if _features is None:
        raise RuntimeError("Call configure_clip() before running retrieval")
    if video_id not in _features:
        raise KeyError(f"Missing image embeddings for {video_id}")
    images = np.asarray(_features[video_id], dtype=np.float32)
    if images.ndim != 2 or images.shape[1] != 512:
        raise ValueError(f"Expected (T, 512) ViT-B/32 features, got {images.shape}")
    if not descriptions:
        return []
    texts = [d["description"] for d in descriptions]
    queries = _encode_text(texts)
    if queries.shape[1] != images.shape[1]:
        raise ValueError("CLIP image/text feature dimensions do not match")

    retrieved = []
    observed = set(sample_idx)
    for desc, query in zip(descriptions, queries):
        segment = int(desc["segment_id"]) - 1
        if not (0 <= segment < len(sample_idx) - 1):
            continue
        start, end = sample_idx[segment], sample_idx[segment + 1]
        candidates = [i for i in range(start + 1, end) if i not in observed and 1 <= i <= len(images)]
        if not candidates:
            continue
        similarity = images[np.array(candidates) - 1] @ query.astype(np.float32)
        winner = candidates[int(np.argmax(similarity))]
        retrieved.append(winner)
        observed.add(winner)
    return sorted(set(retrieved))
