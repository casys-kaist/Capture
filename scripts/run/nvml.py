import time
import csv
from pynvml import *

# Initialize NVML
nvmlInit()

# Get the first GPU handle
handle = nvmlDeviceGetHandleByIndex(0)

# Open CSV file for writing
with open('gpu_usage.csv', mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["timestamp", "gpu_usage", "memory_usage"])

    try:
        while True:
            timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
            gpu_util = nvmlDeviceGetUtilizationRates(handle).gpu
            mem_util = nvmlDeviceGetUtilizationRates(handle).memory
            writer.writerow([timestamp, gpu_util, mem_util])
            print(f"{timestamp}: GPU Usage: {gpu_util}%, Memory Usage: {mem_util}%")
            time.sleep(5)
    except KeyboardInterrupt:
        print("Stopping monitoring...")

# Shutdown NVML
nvmlShutdown()
