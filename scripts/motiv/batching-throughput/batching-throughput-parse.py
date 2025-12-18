from pathlib import Path
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from _internal.pymemorial import MStat

path = Path(Path.cwd() / "results")
files = list(path.glob("*.txt"))

stats: list[MStat] = []
print(files)
for file in files:
    stats.append(MStat().parse(file))

MStat.write_csv(stats, "results.csv")
