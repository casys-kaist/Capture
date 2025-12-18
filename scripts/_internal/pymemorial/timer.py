"""Timer utilities for performance measurement."""
import time
import torch


class MTimer:
    """Context manager for CPU timing."""

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.end = time.perf_counter()
        self.interval = self.end - self.start

    def to_sec(self):
        """Return elapsed time in seconds."""
        return self.interval

    def to_ms(self):
        """Return elapsed time in milliseconds."""
        return self.interval * 1_000


class CudaTimer(MTimer):
    """Context manager for CUDA timing using events."""

    def __init__(self, stream: torch.cuda.Stream = None):
        self.start_event = torch.cuda.Event(enable_timing=True)
        self.end_event = torch.cuda.Event(enable_timing=True)
        self.stream = stream

    def __enter__(self):
        self.start_event.record()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.end_event.record()
        if self.stream is None:
            torch.cuda.synchronize()
        else:
            self.stream.synchronize()
        self.interval = self.start_event.elapsed_time(self.end_event) / 1_000
