import torch
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from _internal.pymemorial import MTimer


def main():
    num_rows = 10000
    hidden_size = 9000
    num_compactions = 10000
    src = torch.randint(0, num_rows, (num_compactions,))
    dst = torch.randint(0, num_rows, (num_compactions,))
    x = torch.randn(num_rows, hidden_size)

    with MTimer() as t:
        x[dst] = x[src]
    print(f"{t.to_ms()} ms")


if __name__ == "__main__":
    main()
