import csv
import inspect
from pathlib import Path

from msccl.language import MSCCLProgram, ThreadblockPolicy, chunk, Buffer
from msccl.language.collectives import AllReduce
from msccl.topologies import fully_connected

from msccl.programs.allreduce_a100_ring import allreduce_ring


ARTIFACTS_DIR = Path("artifacts/experiments")
_PROTO_PARAM = "protocol" in inspect.signature(MSCCLProgram.__init__).parameters


def allreduce_allpairs_cs(size, chunk_size):
    for r1 in range(size):
        for r2 in range(size):
            if r1 != r2:
                index = r2 * chunk_size
                c = chunk(r1, Buffer.input, index, size=chunk_size)
                c.copy(r2, "scratch", sendtb=r2, recvtb=r1)

    for r in range(size):
        for offset in range(chunk_size):
            dst_index = r * chunk_size + offset
            c = chunk(r, Buffer.input, dst_index)
            for k in range(size - 1):
                scratch_index = k * chunk_size + offset
                c = c.reduce(chunk(r, "scratch", scratch_index), sendtb=(offset % size))

    for r1 in range(size):
        for r2 in range(size):
            if r1 != r2:
                index = r1 * chunk_size
                c = chunk(r1, Buffer.input, index, size=chunk_size)
                c.copy(r2, Buffer.input, index, sendtb=r2, recvtb=r1)


def build(
    group,
    name,
    num_ranks,
    topology,
    collective,
    algorithm_call,
    *,
    protocol="Simple",
    instr_fusion=False,
    threadblock_policy=ThreadblockPolicy.manual,
):
    kwargs = dict(
        threadblock_policy=threadblock_policy,
        instr_fusion=instr_fusion,
        check_xml=False,
    )
    if _PROTO_PARAM:
        kwargs["protocol"] = protocol

    program = MSCCLProgram(name, topology, collective, 1, **kwargs)
    with program:
        algorithm_call()
        xml = program.generate_xml()

    group_dir = ARTIFACTS_DIR / group
    group_dir.mkdir(parents=True, exist_ok=True)
    path = group_dir / f"{name}.xml"
    path.write_text(xml, encoding="utf-8")
    print(f"  -> {path}")
    return f"{group}/{name}.xml", num_ranks


def compare_algorithms():
    entries = []
    for n in (4, 8, 16):
        print(f"[algorithms] ring n={n}")
        entries.append(
            build(
                group="algorithms",
                name=f"ring_n{n}",
                num_ranks=n,
                topology=fully_connected(n),
                collective=AllReduce(n, n, True),
                algorithm_call=lambda n=n: allreduce_ring(n, 1),
            )
        )
    for n in (4, 8, 16):
        print(f"[algorithms] allpairs_cs1 n={n}")
        entries.append(
            build(
                group="algorithms",
                name=f"allpairs_cs1_n{n}",
                num_ranks=n,
                topology=fully_connected(n),
                collective=AllReduce(n, n, True),
                algorithm_call=lambda n=n: allreduce_allpairs_cs(n, 1),
            )
        )
    return entries


def sweep_channels():
    entries = []
    n = 8
    for ch in (1, 2, 4, 8):
        print(f"[channels] ring n={n} ch={ch}")
        try:
            entries.append(
                build(
                    group="channels",
                    name=f"ring_n{n}_ch{ch}",
                    num_ranks=n,
                    topology=fully_connected(n),
                    collective=AllReduce(n, n, True),
                    algorithm_call=lambda ch=ch: allreduce_ring(n, ch),
                )
            )
        except Exception as e:
            print(f"  [!] {type(e).__name__}: {e}")
    return entries


def sweep_instr_fusion():
    entries = []
    n = 8
    for fusion in (False, True):
        print(f"[instr_fusion] ring n={n} fusion={int(fusion)}")
        try:
            entries.append(
                build(
                    group="instr_fusion",
                    name=f"ring_n{n}_fusion{int(fusion)}",
                    num_ranks=n,
                    topology=fully_connected(n),
                    collective=AllReduce(n, n, True),
                    algorithm_call=lambda: allreduce_ring(n, 1),
                    instr_fusion=fusion,
                    threadblock_policy=ThreadblockPolicy.auto,
                )
            )
        except Exception as e:
            print(f"  [!] {type(e).__name__}: {e}")
    return entries


def write_manifest(entries):
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS_DIR / "manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["xml", "num_ranks"])
        for xml_rel, num_ranks in entries:
            w.writerow([xml_rel, num_ranks])
    print(f"  -> {path}")


if __name__ == "__main__":
    entries = []
    for title, fn in [
        ("algorithms", compare_algorithms),
        ("channels", sweep_channels),
        ("instr_fusion", sweep_instr_fusion),
    ]:
        print(f"\n=== {title} ===")
        entries.extend(fn())
    write_manifest(entries)
    print(f"\nFinished. Results in ./{ARTIFACTS_DIR}/")
