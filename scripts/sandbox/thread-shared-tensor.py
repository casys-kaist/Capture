import torch
import threading
import concurrent.futures
import queue
import time


def store_act_worker(
    layer_idx: int,
    event_act_stored: torch.cuda.Event,
    host_buf: torch.Tensor,
    host_caches: torch.Tensor,
    host_dst_indices: torch.Tensor,
    num_selected_tokens: int,
):
    # TODO(shlee): Pass host_caches as host_i_cache_view
    # host_i_cache_view = host_caches[layer_idx].view(
    #         gpu_num_blocks * cache_block_size, icache_hidden_size
    #     )
    event_act_stored.synchronize()
    host_caches.index_copy_(0, host_dst_indices, host_buf[:num_selected_tokens])


def store_act():
    # Create tensor size and dummy data
    num_layers = 4
    block_size = 16
    num_host_i_blocks = 32000
    num_recompute_tokens = 32000
    num_selected_rows = 32000
    host_caches = [
        torch.ones(num_host_i_blocks * block_size, 4096) for _ in range(num_layers)
    ]
    host_bufs = [
        torch.zeros(num_recompute_tokens, 4096),
        torch.zeros(num_recompute_tokens, 4096),
    ]
    gpu_bufs = [
        torch.rand(num_recompute_tokens, 4096).cuda() for _ in range(num_layers)
    ]
    host_dst_indices = torch.arange(num_selected_rows)

    # Create CUDA event
    event_act_stored = torch.cuda.Event(interprocess=True)

    tp0 = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    tp1 = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    tp = [tp0, tp1]
    futures = [None, None]

    # Put tasks in queue
    for i in range(num_layers):
        if futures[i % 2] is not None:
            for future in concurrent.futures.as_completed([futures[i % 2]]):
                result = future.result()

        host_bufs[i % 2].copy_(gpu_bufs[i], non_blocking=True)
        event_act_stored.record()
        futures[i % 2] = tp[i % 2].submit(
            store_act_worker,
            i,
            event_act_stored,
            host_bufs[i % 2],
            host_caches[i],
            host_dst_indices,
            num_selected_rows,
        )

    for future in concurrent.futures.as_completed(futures):
        result = future.result()

    # Print results
    for i, host_cache in enumerate(host_caches):
        print(f"Layer {i} cache: {host_cache}")


if __name__ == "__main__":
    store_act()
