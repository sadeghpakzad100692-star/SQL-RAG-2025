"""Offline text embedders package."""

from app.embedders.base import BaseTextEmbedder
from app.embedders.factory import create_text_embedder

__all__ = ["BaseTextEmbedder", "create_text_embedder"]
