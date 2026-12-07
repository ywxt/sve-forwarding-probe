# Time the retain benches of every built variant, interleaved, sharded over CPUs.
# Usage: measure.py <workdir> <rounds> <cpu,cpu,...>
import concurrent.futures
import json
import os
import re
import subprocess
import sys
from pathlib import Path

work = Path(sys.argv[1])
rounds = int(sys.argv[2])
cpus = [int(c) for c in sys.argv[3].split(",")]
versions = ("scalar", "before", "after", "c256", "c64")
filters = ["bench_retain", "--skip", "retain_iter", "--skip", "retain_unstable", "--skip", "retain_back"]


def command(version):
    binary = (work / version / "bin.txt").read_text().strip()
    libs = [str(p) for p in (work / version / "build").glob("*/stage1/lib")]
    libs += [str(p) for p in (work / version / "build").glob("*/stage1/lib/rustlib/*/lib")]
    env = dict(os.environ, LD_LIBRARY_PATH=":".join(libs + [os.environ.get("LD_LIBRARY_PATH", "")]), RUST_TEST_THREADS="1")
    return binary, env


names = None
for v in versions:
    binary, env = command(v)
    listed = subprocess.check_output([binary, "--list", "--bench", *filters], env=env, text=True)
    got = re.findall(r"^([^\n]+): benchmark$", listed, re.M)
    assert names is None or got == names, v
    names = got
print(f"matched {len(names)} benchmarks", flush=True)
heavy = [n for n in names if n.endswith("100000") or "100000_" in n]
light = [n for n in names if n not in heavy]
shards = [light[i::len(cpus)] for i in range(len(cpus))]
for i, n in enumerate(heavy):
    shards[i % len(cpus)].append(n)
(work / "shards.json").write_text(json.dumps(dict(zip(map(str, cpus), shards)), indent=2))


def run_shard(i):
    cpu, batch = cpus[i], shards[i]
    for r in range(rounds):
        k = (r + i) % len(versions)
        for v in versions[k:] + versions[:k]:
            binary, env = command(v)
            log = work / v / f"cpu{cpu}-round{r + 1}.log"
            with log.open("w") as out:
                subprocess.run(["taskset", "-c", str(cpu), binary, "--bench", "--test-threads", "1", "--exact", *batch],
                               env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
            got = re.findall(r"^test ([^\n]+?)\s+\.\.\. bench:", log.read_text(), re.M)
            assert sorted(got) == sorted(batch), (log, len(got), len(batch))
        print(f"cpu {cpu} round {r + 1} done", flush=True)


with concurrent.futures.ThreadPoolExecutor(len(cpus)) as pool:
    list(pool.map(run_shard, range(len(cpus))))
print("all done", flush=True)
