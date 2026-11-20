"""Streamlit cache boundary: views reuse backend results across UI reruns."""
import streamlit as st
import torch

from src.inference.loader import load_pretrained
from src.inference.pipeline import run_inference


@st.cache_resource(show_spinner=False, max_entries=4)
def load_pretrained_cached(stem: str, config: dict):
    """Reuse the same read-only, evaluation-mode model and scaler."""
    return load_pretrained(stem, config)


@st.cache_data(show_spinner=False, max_entries=3)
def run_inference_cached(
    stem: str,
    file_bytes_test: bytes,
    filename: str,
    config: dict,
    threshold: float,
    train_stats: dict,
    top_k: int,
    _model,
    _device: torch.device,
    _scaler,
):
    """Run inference once per machine, CSV contents and scoring settings.

    The model/scaler/device are non-hashable cache parameters. Machine stem is
    an explicit hashed argument, preventing cross-model cache collisions.
    Top-K is also hashed: changing it triggers genuinely new inference.
    """
    return run_inference(
        _model=_model,
        _device=_device,
        _scaler=_scaler,
        file_bytes_test=file_bytes_test,
        filename=filename,
        config=config,
        threshold=threshold,
        train_stats=train_stats,
        top_k=top_k,
    )
