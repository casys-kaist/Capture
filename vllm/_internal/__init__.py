"""Internal utilities for capture vllm package."""
from vllm._internal.singleton import BaseSingleTon
from vllm._internal.colors import Colors, printwc

__all__ = ["BaseSingleTon", "Colors", "printwc"]
