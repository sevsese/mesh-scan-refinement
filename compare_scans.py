"""Compare co-registered STL variants in the same source-fitted crease regions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import hybrid_scan
import reconstruct as mesh
import refine


CUTS = np.linspace(-0.72, 0.72, 5)
SECTIONS = [("full", CUTS[0], CUTS[-1]), *[
    (f"part_{i}", start, end) for i, (start, end) in enumerate(zip(CUTS[:-1], CUTS[1:]), 1)
]]


def read_regions(settings, filename):
    data = json.loads(settings.read_text(encoding="utf-8-sig"))
    if isinstance(data, dict):
        if filename not in data:
            raise ValueError(f"No settings for {filename}")
        data = data[filename].get("creases")
    if not isinstance(data, list) or not data:
        raise ValueError("Expected a non-empty list of crease regions")
    names = set()
    for spec in data:
        name = spec["name"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Each crease needs a unique non-empty name")
        names.add(name)
        if not spec["run"][0] < spec["run"][1] or min(spec["band"], spec["max_move"]) <= 0:
            raise ValueError(f"Invalid longitudinal range, band or movement limit for {name}")
        axes = np.asarray(spec.get("axes", np.eye(3)))
        if axes.shape != (3, 3) or not np.allclose(axes @ axes.T, np.eye(3), atol=1e-6):
            raise ValueError(f"Non-orthonormal axes for {name}")
    return data


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def local_faces(vertices, faces, specs):
    """Crop all ROIs in one pass over face centers, including both fit flanks."""
    bounds = [refine.crease_bounds(spec, [spec["region"], *spec["flanks"]]) for spec in specs]
    selected = [[] for _ in specs]
    for start in range(0, len(faces), 100_000):
        chunk = faces[start:start + 100_000]
        centers = vertices[chunk].mean(axis=1)
        for pieces, box in zip(selected, bounds):
            inside = mesh.inside(centers, box)
            if inside.any():
                pieces.append(chunk[inside])
    return [np.concatenate(pieces) if pieces else faces[:0] for pieces in selected]


def plot_profiles(path, spec, curves):
    from PIL import Image, ImageDraw, ImageFont

    left, top, right, bottom = 65, 40, 740, 330
    image = Image.new("RGB", (790, bottom + 80 + 24*len(curves)), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=16)
    draw.text((left, 8), spec["name"], fill="#18202c", font=font)
    for angle in (0, 15, 45, 75, 90):
        y = bottom - (bottom-top)*angle/90
        draw.line((left, y, right, y), fill="#d5dce2")
        draw.text((18, y-8), f"{angle}°", fill="#394957", font=font)
    band = spec["band"]
    for fraction in (-1, 0, 1):
        x = left + (fraction+1)*(right-left)/2
        draw.text((x, bottom+3), f"{fraction*band:.3g}", anchor="ma", fill="#394957", font=font)
    draw.text((left, bottom+26), "Distance across crease (STL units) / Normal angle (degrees)",
              fill="#394957", font=font)
    for i, (label, (positions, angles, width)) in enumerate(curves):
        color = f"hsl({(209+137*i)%360}, 72%, 32%)"
        xy = [(left+(x/band+1)*(right-left)/2, bottom-(bottom-top)*np.clip(y, 0, 90)/90)
              for x, y in zip(positions, angles)]
        for j, (x, y) in enumerate(xy):
            draw.ellipse((x-2, y-2, x+2, y+2), fill=color)
            if j and positions[j] - positions[j-1] < 1.5 * (2*band/28):
                draw.line((xy[j-1], (x, y)), fill=color, width=2)
        value = f"{width:.5g}" if width is not None else "unresolved"
        draw.text((left, bottom+55+24*i), f"{label} | width {value}", fill=color, font=font)
    image.save(path)


def compare(original, variants, settings, output):
    labels = [str(label) for label, _ in variants]
    if len(set(["Original", *labels])) != len(labels)+1:
        raise ValueError("Variant labels must be unique; Original is reserved")
    specs = read_regions(settings, original.name)
    rows = []
    curves = [[] for _ in specs]
    models, original_widths = {}, {}
    for i, (label, path) in enumerate([("Original", original), *variants]):
        digest = fingerprint(path)
        if i == 0:
            original_digest = digest
        vertices, faces, declared = mesh.read_stl(path)
        del declared
        for index, (spec, local) in enumerate(zip(specs, local_faces(vertices, faces, specs))):
            name = spec["name"]
            if i == 0:
                try:
                    model, _ = refine.fit_flanks(*mesh.geometry(vertices, local)[:2], spec)
                    models[name] = (model, "")
                except ValueError as exc:
                    models[name] = (None, f"Source flank fit: {exc}")
            model, fit_error = models[name]
            for section, start, end in SECTIONS:
                adaptive = "axes" in spec
                minimum = 7 if adaptive else (12 if section == "full" else 6)
                u, angle, width = (), (), None
                detail = fit_error
                if model is not None:
                    try:
                        u, angle, width = refine.profile(vertices, local, spec, model, (start, end), minimum)
                        if adaptive:
                            width = hybrid_scan.adaptive_width(u, angle, spec, model)
                        if width is None:
                            detail = "Insufficient profile support or threshold crossing"
                    except ValueError as exc:
                        detail = str(exc)
                if i == 0:
                    original_widths[name, section] = width
                before = original_widths[name, section]
                lo, hi = spec["run"]
                rows.append(dict(crease=name, variant=label, section=section,
                                 start=lo + (hi-lo)*(start+1)/2, end=lo + (hi-lo)*(end+1)/2,
                                 threshold="18-82% flank turn" if adaptive else "15-75 deg",
                                 min_faces_per_bin=minimum, supported_bins=len(u), bin_step=2*spec["band"]/28,
                                 width=width, width_delta=None if before is None or width is None else width-before,
                                 status="confirmed" if width is not None else "unresolved", detail=detail,
                                 source_sha256=original_digest, mesh_sha256=digest, plot=f"profile_{index+1:02d}.png"))
                if section == "full":
                    curves[index].append((label, (u, angle, width)))
        del vertices, faces
    output.mkdir(parents=True, exist_ok=True)
    for index, spec in enumerate(specs):
        plot_profiles(output / f"profile_{index+1:02d}.png", spec, curves[index])
    mesh.write_csv(output / "profiles.csv", rows)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Original scan used for all flank fits")
    parser.add_argument("--variant", nargs=2, metavar=("LABEL", "STL"), action="append", required=True)
    parser.add_argument("--settings", type=Path, required=True, help="Per-file crease settings or saved *_regions.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        rows = compare(args.input, [(label, Path(path)) for label, path in args.variant], args.settings, args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    resolved = sum(row["status"] == "confirmed" for row in rows)
    print(f"{resolved}/{len(rows)} confirmed measurements; {args.output / 'profiles.csv'}")


if __name__ == "__main__":
    main()
