"""Exercise the compiled auditor on independently constructed triangle soups."""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def binary(faces):
    head = b"solid binary fixture".ljust(80, b"\0") + struct.pack("<I", len(faces))
    return head + b"".join(struct.pack("<12fH", 0, 0, 0, *a, *b, *c, 0) for a, b, c in faces)


def ascii_stl(faces):
    lines = ["solid fixture"]
    for face in faces:
        lines += ["facet normal 0 0 0", "outer loop"]
        lines += [f"vertex {x} {y} {z}" for x, y, z in face]
        lines += ["endloop", "endfacet"]
    return ("\n".join([*lines, "endsolid fixture", ""])).encode("ascii")


def run(executable, folder, name, data, code, expected, *, require_closed=False):
    path = folder / (name + ".stl")
    path.write_bytes(data)
    options = ["--require-closed"] if require_closed else []
    proc = subprocess.run([executable, *options, str(path)], text=True, capture_output=True)
    output = proc.stdout.splitlines()
    if proc.returncode != code or any(line not in output for line in expected):
        raise AssertionError(f"{name}: expected {code}, {expected}; got {proc.returncode}\n{proc.stdout}{proc.stderr}")
    return output


def main(executable):
    a, b, c, d = (0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2)
    tetra = [(a, c, b), (a, b, d), (a, d, c), (b, c, d)]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for encoder in (binary, ascii_stl):
            run(executable, folder, encoder.__name__, encoder(tetra), 0,
                ["vertices=4", "boundary_edges=0", "intersection_pairs=0"], require_closed=True)
        run(executable, folder, "open", binary([(a, b, c)]), 1,
            ["boundary_edges=3", "intersection_pairs=0"], require_closed=True)
        run(executable, folder, "normal_adjacent_edge", binary([(a, b, c), (b, a, (0, -1, 0))]), 0,
            ["intersection_pairs=0"])
        overlap = [(a, b, c), (b, a, (.5, .5, 0))]
        run(executable, folder, "adjacent_edge_overlap", binary(overlap), 1, ["intersection_pairs=1", "pair=0,1"])
        # A continuous fan keeps the shared vertex manifold. Faces 0 and 2 meet
        # along a segment extending into face 0, although they share only vertex A.
        tip = (.6, .6, 1)
        fan = [(a, b, c), (a, c, tip)]
        run(executable, folder, "normal_adjacent_vertex", binary(fan + [(a, tip, (-1, 0, 1))]), 0,
            ["intersection_pairs=0"])
        run(executable, folder, "adjacent_vertex_crosses", binary(fan + [(a, tip, (.6, .6, -1))]), 1,
            ["intersection_pairs=1", "pair=0,2"])
        crossing = [(a, b, c), ((.2, .2, -1), (.4, .2, 1), (.2, .4, 1))]
        run(executable, folder, "nonincident", binary(crossing), 1, ["intersection_pairs=1", "pair=0,1"])
        run(executable, folder, "inconsistent", binary([(a, b, c), (a, b, d)]), 1, ["status=invalid_topology"])
        run(executable, folder, "nonmanifold_edge", binary([(a, b, c), (b, a, d), (a, b, (0, -1, 0))]), 1,
            ["status=invalid_topology"])
        run(executable, folder, "nonmanifold_vertex", binary([(a, b, c), (a, d, (-1, 0, 0))]), 1,
            ["status=invalid_topology"])
        run(executable, folder, "duplicates", binary([(a, b, c), (c, b, a)]), 1, ["duplicate_faces=1"])
        run(executable, folder, "degenerate", binary([(a, b, (1, 0, 0)), (b, b, c)]), 1, ["degenerate_faces=2"])
        run(executable, folder, "truncated", binary(tetra)[:-1], 2, [])
        run(executable, folder, "empty", binary([]), 2, [])
        run(executable, folder, "nonfinite", binary([(a, b, (float("nan"), 1, 0))]), 2, [])
        many = [[(x+4*i, y, z) for x, y, z in f] for i in range(13) for f in overlap]
        report = run(executable, folder, "bounded_output", binary(many), 1, ["intersection_pairs=13"])
        if sum(line.startswith("pair=") for line in report) != 10:
            raise AssertionError("Expected exactly ten example pairs")


if __name__ == "__main__":
    main(sys.argv[1])
