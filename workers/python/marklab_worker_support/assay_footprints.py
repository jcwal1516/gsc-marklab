"""Physical assay support and agreement with independently declared tissue geometry."""

import numpy as np
import shapely
from scipy.stats import rankdata
from shapely.geometry import box, shape

from . import protocol
from .protocol import number, obj


def identifier(value):
    """Require an identifier under the one rule of ``protocol.is_identifier``."""
    return protocol.identifier(value, "ID")


def description(value):
    """Require free text (assay descriptions, support, measurement names) of 1..512 characters."""
    if not isinstance(value, str) or not value.strip() or len(value) > 512:
        raise ValueError("Measurement descriptions must contain 1..512 characters")
    return value


def bounded_list(value, name, maximum, minimum=1):
    if not isinstance(value, list) or not minimum <= len(value) <= maximum:
        raise ValueError(f"{name} must contain {minimum}..{maximum} entries")
    return value


def identifiers(values, maximum, minimum=1):
    items = [identifier(s) for s in bounded_list(values, "identifiers", maximum, minimum)]
    if len(set(items)) != len(items):
        raise ValueError("Duplicate identifier")
    return items


def coordinate(pair):
    if not isinstance(pair, list) or len(pair) != 2:
        raise ValueError("A physical coordinate must have two components in micrometres")
    return tuple(number(x, "coordinate", -1e9, 1e9) for x in pair)


def geometry(value, kinds):
    obj(value, {"type", "coordinates"}, "GeoJSON")
    if value["type"] not in kinds:
        raise ValueError(f"Expected one of {sorted(kinds)}")
    g = shape(value)
    if (
        g.is_empty
        or g.has_z
        or not np.isfinite(shapely.get_coordinates(g)).all()
        or shapely.get_num_coordinates(g) > 200_000
        or not g.is_valid
        or any(abs(v) > 1e9 for v in g.bounds)
    ):
        raise ValueError("Empty, non-finite, non-2D, oversized, or invalid geometry")
    return g


AREAS = {"Polygon", "MultiPolygon"}
LINES = {"LineString", "MultiLineString"}


def front_labels(spec):
    obj(spec, {"operation", "frame", "kind", "tolerance_um", "locations"}, "front labels")
    frame = identifier(spec["frame"])
    tolerance = number(spec["tolerance_um"], "tolerance_um", 0, 1e8)
    distances, border = [], []
    for row in bounded_list(spec["locations"], "locations", 250_000):
        obj(row, {"distance_um", "is_border"}, "labelled location")
        if not isinstance(row["is_border"], bool):
            raise ValueError("Border reference labels must be booleans")
        border.append(row["is_border"])
        distances.append(abs(number(row["distance_um"], "distance_um")))
    mask, dist = np.asarray(border), np.asarray(distances)
    pos, neg = int(mask.sum()), int((~mask).sum())
    auc = None
    if pos and neg:
        ranks = rankdata(-dist)
        auc = float((ranks[mask].sum() - pos * (pos + 1) / 2) / (pos * neg))
    return dict(
        operation="geometry",
        kind="front_labels",
        frame=frame,
        tolerance_um=tolerance,
        border=pos,
        interior=neg,
        proximity_auroc=auc,
        border_within_tolerance=float(np.mean(dist[mask] <= tolerance)) if pos else None,
        interior_within_tolerance=float(np.mean(dist[~mask] <= tolerance)) if neg else None,
    )


def compare_geometry(spec):
    if spec.get("kind") == "front_labels":
        return front_labels(spec)
    obj(spec, {"operation", "frame", "kind", "tolerance_um", "predicted", "reference"}, "geometry")
    frame = identifier(spec["frame"])
    tolerance = number(spec["tolerance_um"], "tolerance_um", 0, 1e8)
    kind = spec["kind"]
    if kind not in ("mask", "front"):
        raise ValueError("kind must be mask or front")
    a, b = [
        geometry(spec[key], AREAS if kind == "mask" else LINES)
        for key in ("predicted", "reference")
    ]
    out = dict(operation="geometry", frame=frame, kind=kind, tolerance_um=tolerance)
    if kind == "mask":
        intersection = a.intersection(b).area
        out.update(
            dice=2 * intersection / (a.area + b.area),
            iou=intersection / (a.area + b.area - intersection),
            predicted_area_um2=a.area,
            reference_area_um2=b.area,
        )
        a, b = a.boundary, b.boundary
    if min(a.length, b.length) <= 0:
        raise ValueError("Both boundaries must have positive length")
    # Fraction of each trace within the stated physical tolerance of the other.
    out["predicted_coverage"] = (
        a.intersection(b.buffer(tolerance) if tolerance else b).length / a.length
    )
    out["reference_coverage"] = (
        b.intersection(a.buffer(tolerance) if tolerance else a).length / b.length
    )
    return out


def assign_footprints(spec):
    obj(spec, {"operation", "frame", "uncertainty_um", "observations", "regions"}, "footprints")
    frame = identifier(spec["frame"])
    uncertainty = number(spec["uncertainty_um"], "uncertainty_um", 0, 1e8)
    ids, xy, radii = [], [], []
    for row in bounded_list(spec["observations"], "observations", 250_000):
        obj(row, {"id", "xy_um"} | ({"radius_um"} if "radius_um" in row else set()), "observation")
        radii.append(number(row.get("radius_um", 0), "capture radius", 0, 1e8))
        ids.append(identifier(row["id"]))
        xy.append(coordinate(row["xy_um"]) if row["xy_um"] is not None else None)
    boundary_widths = uncertainty + np.asarray(radii)
    margin = float(boundary_widths.max())
    observed = set(ids)
    if len(observed) != len(ids):
        raise ValueError("Duplicate observation ID within the section")
    regions = bounded_list(spec["regions"], "regions", 10_000)
    identifiers([r["id"] for r in regions], 10_000)
    assigned, results = set(), []
    points = tree = None
    declared_once, reference_once = set(), set()
    candidates_used = 0
    for region in regions:
        excluded = []
        if "polygon" in region:
            obj(region, {"id", "polygon"}, "polygon region")
            g = geometry(region["polygon"], AREAS)
            if tree is None:
                if any(pos is None for pos in xy):
                    raise ValueError(
                        "Polygon membership requires physical coordinates for every observation"
                    )
                points = shapely.points(np.asarray(xy))
                tree = shapely.STRtree(points)
            x0, y0, x1, y1 = g.bounds
            indices = tree.query(box(x0 - margin, y0 - margin, x1 + margin, y1 + margin))
            candidates_used += len(indices)
            if candidates_used > 2_000_000:
                raise ValueError("Polygon/observation comparison limit exceeded")
            local = points[indices]
            inside = shapely.covers(g, local)
            boundary = shapely.distance(local, g.boundary) <= boundary_widths[indices]
            members = {ids[i] for i in indices[inside & ~boundary]}
            excluded = sorted(ids[i] for i in indices[boundary])
            disputed = set()
        else:
            fields = {"id", "barcodes"}
            if "reference_barcodes" in region:
                fields.add("reference_barcodes")
            obj(region, fields, "barcode region")
            declared = set(identifiers(region["barcodes"], 250_000, 0))
            reference = set(
                identifiers(region.get("reference_barcodes", region["barcodes"]), 250_000, 0)
            )
            if declared_once & declared or reference_once & reference:
                raise ValueError("Barcode assigned to two regions by one membership source")
            declared_once.update(declared)
            reference_once.update(reference)
            if (declared | reference) - observed:
                raise ValueError("Barcode absent from the declared observation universe")
            members, disputed = declared & reference, declared ^ reference
        if assigned & members:
            raise ValueError("An observation belongs to multiple admitted assay regions")
        assigned.update(members)
        results.append(
            dict(
                id=region["id"],
                members=sorted(members),
                disputed=sorted(disputed),
                uncertain_boundary=excluded,
            )
        )
    return dict(
        operation="footprints",
        frame=frame,
        uncertainty_um=uncertainty,
        observations=len(ids),
        admitted=len(assigned),
        unassigned=len(ids) - len(assigned),
        regions=results,
    )


def summarize(spec):
    """Aggregate declared observation columns over the same admitted capture support."""
    obj(
        spec,
        {"operation", "frame", "uncertainty_um", "observations", "regions", "measurements"},
        "summarize",
    )
    rules = bounded_list(spec["measurements"], "measurements", 64)
    names = [description(rule["name"]) for rule in rules]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate measurement name")
    for rule in rules:
        obj(rule, {"name", "column", "statistic", "where"}, "measurement")
        identifier(rule["column"])
        if rule["statistic"] not in ("mean", "median", "sum"):
            raise ValueError("Select mean, median or sum")
        if rule["where"] is not None:
            identifier(rule["where"])
    locations, columns = [], {}
    required = {rule["column"] for rule in rules} | {
        rule["where"] for rule in rules if rule["where"]
    }
    gates = {rule["where"] for rule in rules if rule["where"]}
    for row in bounded_list(spec["observations"], "observations", 250_000):
        obj(
            row,
            {"id", "xy_um", "values"} | ({"radius_um"} if "radius_um" in row else set()),
            "observation",
        )
        obj(row["values"], required, "observation values")
        locations.append({k: v for k, v in row.items() if k != "values"})
        values = {}
        for key, value in row["values"].items():
            if value is not None:
                number(value, key)
                if key in gates and value not in (0, 1):
                    raise ValueError("An inclusion gate must be zero, one or missing")
            values[key] = value
        columns[row["id"]] = values
    support = assign_footprints(
        dict(
            operation="footprints",
            frame=spec["frame"],
            uncertainty_um=spec["uncertainty_um"],
            regions=spec["regions"],
            observations=locations,
        )
    )
    support["operation"] = "summarize"
    for region in support["regions"]:
        summaries = {}
        for rule in rules:
            data = []
            for cell in region["members"]:
                v = columns[cell]
                if (rule["where"] is None or v[rule["where"]] == 1) and v[
                    rule["column"]
                ] is not None:
                    data.append(v[rule["column"]])
            fn = {"mean": np.mean, "median": np.median, "sum": np.sum}[rule["statistic"]]
            summaries[rule["name"]] = {
                "value": float(fn(data)) if data else None,
                "support": len(data),
            }
        region["measurements"] = summaries
    return support
