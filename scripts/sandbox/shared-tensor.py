import torch
import torch.multiprocessing as mp
import time


def store_act_worker(
    task_queue: mp.JoinableQueue,
    event_act_stored: torch.cuda.Event,
    host_buf: torch.Tensor,
    host_caches: list[torch.Tensor],
):
    # TODO(shlee): Pass host_caches as host_i_cache_view
    # host_i_cache_view = host_caches[layer_idx].view(
    #         gpu_num_blocks * cache_block_size, icache_hidden_size
    #     )
    host_dst_indices: torch.Tensor = None
    while True:
        task = task_queue.get()
        if task is None:
            task_queue.task_done()
            break

        layer_idx, _host_dst_indices, num_selected_tokens = task

        # TODO(shlee): Need to add sparse feature as well

        if layer_idx == 0 and _host_dst_indices is not None:
            host_dst_indices = _host_dst_indices

        event_act_stored.synchronize()
        host_caches[layer_idx].index_copy_(
            0, host_dst_indices, host_buf[:num_selected_tokens]
        )
        task_queue.task_done()


def store_act():
    # Create tensor size and dummy data
    num_layers = 4
    block_size = 16
    num_host_i_blocks = 1024
    num_recompute_tokens = 1024
    num_selected_rows = 1024
    host_caches = [
        torch.ones(num_host_i_blocks * block_size, 4096).share_memory_()
        for _ in range(num_layers)
    ]
    host_buf = torch.zeros(num_recompute_tokens, 4096).share_memory_()
    gpu_bufs = [
        torch.rand(num_recompute_tokens, 4096).cuda() for _ in range(num_layers)
    ]
    host_dst_indices = torch.arange(num_selected_rows).share_memory_()

    # Create CUDA event
    event_act_stored = torch.cuda.Event(interprocess=True)

    # Create task queue
    task_queue = mp.JoinableQueue()

    # Create process
    p = mp.Process(
        target=store_act_worker,
        args=(task_queue, event_act_stored, host_buf, host_caches),
    )
    p.start()

    # Put tasks in queue
    for i in range(num_layers):
        task_queue.join()
        host_buf.copy_(gpu_bufs[i], non_blocking=True)
        event_act_stored.record()
        task_queue.put((i, host_dst_indices, num_selected_rows))

    # Send termination signal
    task_queue.put(None)

    # Wait until all tasks are completed
    task_queue.join()

    # Terminate the process
    p.join()

    # Print results
    for i, host_cache in enumerate(host_caches):
        print(f"Layer {i} cache: {host_cache}")


def worker(task_queue, result_queue, shared_tensor):
    while True:
        task = task_queue.get()
        if task is None:
            task_queue.task_done()
            break
        index, value, event = task
        event.synchronize()  # Wait until non-blocking copy completes
        shared_tensor[index] = value
        time.sleep(1)
        result_queue.put((index, torch.sum(shared_tensor).item()))
        task_queue.task_done()  # Signal task completion


def main():
    # Create tensors to share
    tensor_size = 10
    src_tensor = torch.ones(tensor_size, device="cuda")
    dst_tensor = torch.zeros(tensor_size, device="cpu")

    # Create CUDA event
    event = torch.cuda.Event(interprocess=True)

    # Create task queue and result queue
    task_queue = mp.JoinableQueue()
    result_queue = mp.Queue()

    # Create processes in advance
    processes = []
    for _ in range(tensor_size):
        p = mp.Process(target=worker, args=(task_queue, result_queue, dst_tensor))
        p.start()
        processes.append(p)

    # Create 10 tensors and put tasks in queue
    for i in range(tensor_size):
        # src_tensor.fill_(i + 1)  # Fill src_tensor with i+1
        dst_tensor.copy_(src_tensor, non_blocking=True)
        event.record()  # Record non-blocking copy

        task_queue.put((i, 1, event))
        task_queue.join()  # Wait until current task completes

    # Send termination signal
    for _ in processes:
        task_queue.put(None)

    # Wait until all processes terminate
    for p in processes:
        p.join()

    # Collect results
    results = []
    while not result_queue.empty():
        result = result_queue.get()
        results.append(result)

    for result in results:
        print(f"Process set index {result[0]} with resulting sum {result[1]}")

    gpu_sum = torch.sum(src_tensor).item()
    print(f"GPU tensor sum: {gpu_sum}")

    # Verify that the sum calculated by worker matches the sum of original GPU src
    for result in results:
        if result[1] != gpu_sum:
            print("The sums do not match!")
            break
    else:
        print("The sums match!")


if __name__ == "__main__":
    mp.set_start_method("spawn")
    store_act()
