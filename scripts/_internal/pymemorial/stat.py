"""Statistics collection and reporting utilities."""
from typing import Union
import os


class MStat:
    """Statistics collector for experiment results."""

    def __init__(self):
        self.stat: dict[str, Union[int, float, str]] = {}

    def add(self, name: str, val: Union[int, float, str]):
        """Add a statistic entry."""
        self.stat[name] = val

    def keys(self):
        return self.stat.keys()

    def values(self):
        return self.stat.values()

    def items(self):
        return self.stat.items()

    def print(self):
        """Print all statistics."""
        for name, val in self.items():
            print(f"[MStat]|{name}|{val}")

    def write(self, path: str, with_print=False):
        """Write statistics to file."""
        with open(path, "w") as f:
            for name, val in self.items():
                f.write(f"[MStat]|{name}|{val}\n")
                if with_print:
                    print(f"[MStat]|{name}|{val}")

    def parse(self, path: str) -> "MStat":
        """Parse statistics from file."""
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if line.startswith("[MStat]"):
                    _, name, val = line.split("|")
                    self.add(name, val)
        return self

    @staticmethod
    def parse_dir(path: str) -> list["MStat"]:
        """Parse all .txt files in directory."""
        stats = []
        for file in os.listdir(path):
            if file.endswith(".txt"):
                stats.append(MStat().parse(os.path.join(path, file)))
        return stats

    @staticmethod
    def write_csv(stats: list["MStat"], path: str, sort_by: list[str] = None):
        """Write multiple statistics to CSV file."""
        column_names = list(stats[0].keys())
        for i in range(1, len(stats)):
            if set(stats[i].keys()) != set(column_names):
                raise ValueError("Column names mismatch")
        if sort_by:
            stats.sort(key=lambda stat: tuple(stat.stat.get(key, "") for key in sort_by))
        with open(path, "w") as f:
            f.write(",".join(column_names) + "\n")
            for stat in stats:
                row = [str(stat.stat.get(col, "")) for col in column_names]
                f.write(",".join(row) + "\n")
