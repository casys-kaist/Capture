import os
import ray
import torch
import time

# Initialize Ray
ray.init()


@ray.remote(num_gpus=1)
def load_tensor(pipeline_id, iteration):
    # MPS setup
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    # Load tensor from host (generate random tensor as example)
    host_tensor = torch.tensor([1.0, 2.0, 3.0], device="cuda") * (
        pipeline_id + 1 + 0.1 * iteration
    )
    print(f"Pipeline {pipeline_id} - Data Loader - Tensor Loaded:", host_tensor)
    return host_tensor


@ray.remote(num_gpus=1)
def matmul_tensor(tensor, pipeline_id):
    # MPS setup
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    # Create matrix and perform multiplication
    matrix = torch.tensor(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], device="cuda"
    )
    result = torch.matmul(matrix, tensor)
    print(f"Pipeline {pipeline_id} - Matrix Multiplier - Result:", result)
    return result


if __name__ == "__main__":
    # Start MPS server
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.system("nvidia-cuda-mps-control -d")

    # Set number of pipelines
    n = 4  # Set to desired number of pipelines

    # Execute tasks
    for iteration in range(3):  # Send data 3 times for each pipeline
        for pipeline_id in range(n):
            tensor_future = load_tensor.remote(pipeline_id, iteration)
            matmul_result = matmul_tensor.remote(tensor_future, pipeline_id)
            ray.get(matmul_result)  # Wait for result (can be processed asynchronously if needed)
            time.sleep(1)  # Wait briefly to space out data sending

    # Terminate MPS server
    os.system("echo quit | nvidia-cuda-mps-control")
