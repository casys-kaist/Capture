import ray
import torch
import time

ray.init()


def curr_time():
    return int(time.time())


@ray.remote(num_gpus=0.5)
class EventProducer:
    def __init__(self):
        self.event = None
        self.dst = torch.zeros((32, 2048, 16, 4096), dtype=torch.float, device="cuda")
        self.src = torch.zeros(
            (32, 2048, 16, 4096), dtype=torch.float, device="cpu", pin_memory=True
        )

    def create_event(self):
        # Create CUDA event
        self.event = torch.cuda.Event(interprocess=True)

        print("CUDA event created.")

        # Get event IPC handle
        ipc_handle = self.event.ipc_handle()

        print("IPC handle obtained.")

        return ipc_handle

    def do(self):
        print("Start sleep: ", curr_time())
        self.dst.copy_(self.src, non_blocking=True)
        self.dst.copy_(self.src, non_blocking=True)
        self.dst.copy_(self.src, non_blocking=True)
        self.dst.copy_(self.src, non_blocking=True)
        self.dst.copy_(self.src, non_blocking=True)
        self.dst.copy_(self.src, non_blocking=True)
        self.event.record(torch.cuda.default_stream())
        print("End sleep: ", curr_time())


@ray.remote(num_gpus=0.5)
class EventConsumer:
    def __init__(self):
        self.event = None

    def set_event(self, ipc_handle):
        # Open event through IPC handle
        self.event = torch.cuda.Event.from_ipc_handle(
            torch.cuda.current_device(), ipc_handle
        )
        print("CUDA event opened.")

    def use_event(self):
        if self.event is None:
            raise ValueError("Event is not set.")

        print("Waiting for the event to be recorded: ", curr_time())
        # self.event.wait(torch.cuda.default_stream())
        self.event.synchronize()
        print("End of wait: ", curr_time())

        torch.matmul(torch.randn(4, 4).cuda(), torch.randn(4, 4).cuda())
        torch.cuda.synchronize()
        print("Matmul done: ", curr_time())


def main():
    # Create producer and consumer instances
    producer = EventProducer.remote()
    consumer = EventConsumer.remote()

    # Producer creates event and gets IPC handle
    ipc_handle = ray.get(producer.create_event.remote())

    # Consumer sets event through IPC handle
    ray.get(consumer.set_event.remote(ipc_handle))

    time.sleep(5)

    # Consumer uses event
    ray.get(producer.do.remote())
    ray.get(consumer.use_event.remote())


if __name__ == "__main__":
    main()
