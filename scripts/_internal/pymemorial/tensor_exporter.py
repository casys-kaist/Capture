"""Tensor export utilities for validation and debugging."""
from typing import Union
import pickle
import os
import torch

from .singleton import BaseSingleTon


class TensorExporter(BaseSingleTon):
    """Singleton for exporting and loading tensors for validation."""

    def init(self):
        self.export_path = None
        self.dict: dict[str, torch.Tensor] = {}

    def export(self, export_path: str):
        """Export all tensors to files."""
        for name, tensor in self.dict.items():
            with open(os.path.join(export_path, f"{name}.pkl"), "wb") as f:
                pickle.dump(tensor, f)

    def get_path_tensor_list(self, path: str) -> list[str]:
        """Get list of tensor names from directory."""
        file_list: list[str] = os.listdir(path)
        file_list = [
            file.split(".")[0] for file in file_list if file.endswith(".pkl")
        ]
        return file_list

    def load(self, load_path: str, name: str):
        """Load tensor into internal dict."""
        with open(os.path.join(load_path, f"{name}.pkl"), "rb") as f:
            self.dict[name] = pickle.load(f)

    def load_only(self, load_path: str, name: str):
        """Load and return tensor without storing."""
        with open(os.path.join(load_path, f"{name}.pkl"), "rb") as f:
            return pickle.load(f)

    def add(self, tensor: Union[torch.Tensor, object] = None, name: str = None):
        """Add tensor to internal dict."""
        assert name is not None
        assert tensor is not None
        if isinstance(tensor, torch.Tensor):
            self.dict[name] = tensor.to("cpu")
        else:
            self.dict[name] = tensor

    def get(self, name: str = None):
        """Get tensor by name."""
        return self.dict[name]

    def get_tensor_list(self) -> list[str]:
        """Get list of stored tensor names."""
        return list(self.dict.keys())

    def clear(self):
        """Clear all stored tensors."""
        self.dict = {}
