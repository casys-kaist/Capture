import time
import torch


class VTimer:
    # Usage example
    # with Timer() as t:
    #     # code block to measure
    #     time.sleep(1)  # wait 1 second
    # print(f"Elapsed time: {t.interval} seconds")

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.end = time.perf_counter()
        self.interval = self.end - self.start

    def to_sec(self, type: type = int):
        return type(self.interval)

    def to_ms(self, type=int):
        return type(self.interval * 1_000)

    def to_us(self, type=int):
        return type(self.interval * 1_000_000)

    def to_ns(self, type=int):
        return type(self.interval * 1_000_000_000)


class VCudaTimer(VTimer):
    def __init__(self, flag_breakdown: bool, stream: torch.cuda.Stream = None):
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.stream = stream
        self.flag_breakdown = flag_breakdown

    def __enter__(self):
        if self.flag_breakdown:
            self.start.record()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.flag_breakdown:
            self.end.record()
            if self.stream is None:
                torch.cuda.synchronize()
            else:
                self.stream.synchronize()
            # NOTE: elapsed_time() returns in ms units.
            self.interval = self.start.elapsed_time(self.end) / 1_000
        else:
            self.interval = 0
