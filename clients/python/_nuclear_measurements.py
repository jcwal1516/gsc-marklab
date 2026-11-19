"""Measurements on the calibrated QuPath contours accepted by upstream_formats."""

import math
from collections import defaultdict

import numpy as np
import shapely
from shapely.affinity import scale
from shapely.geometry import shape

_SHAPE_UNITS = {
    "nucleus_area_um2": "um2",
    "nucleus_perimeter_um": "um",
    "nucleus_circularity": "unitless",
    "nucleus_solidity": "unitless",
    "nucleus_shape_qxx": "unitless",
    "nucleus_shape_qxy": "unitless",
}
_IMAGE_UNITS = {
    "nucleus_pixel_count": "pixels",
    "hematoxylin_mean_od": "OD",
    "eosin_mean_od": "OD",
    "hematoxylin_sd_od": "OD",
    "hematoxylin_semivariance_x_od2": "OD2",
    "hematoxylin_semivariance_y_od2": "OD2",
    "he_residual_rms_od": "OD",
}
NEIGHBOR_DISTANCE = "nucleus_neighbor_distance_um"


def _stain_projection(stain_vectors, white_rgb):
    basis = np.asarray(stain_vectors)
    white = np.asarray(white_rgb)
    if (
        basis.shape != (2, 3)
        or basis.dtype.kind not in "uif"
        or not np.isfinite(basis).all()
        or (basis < 0).any()
        or (basis.max(axis=1) == 0).any()
    ):
        raise ValueError(
            "supply two nonzero finite nonnegative RGB stain vectors, H then E"
        )
    if (
        white.shape != (3,)
        or white.dtype.kind not in "uif"
        or not np.isfinite(white).all()
        or (white <= 0).any()
        or (white > 255).any()
    ):
        raise ValueError(
            "white_rgb must contain three background intensities in (0, 255]"
        )
    white = white.astype(float)
    basis = basis.astype(float)
    basis /= basis.max(axis=1, keepdims=True)
    basis /= np.linalg.norm(basis, axis=1, keepdims=True)
    if np.linalg.cond(basis) > 1000:
        raise ValueError("H and E stain directions are too close to separate")
    normal = np.cross(*basis)
    projection = np.column_stack(
        (np.linalg.pinv(basis), normal / np.linalg.norm(normal))
    )
    od_by_byte = np.log10((white + 1) / (np.arange(256)[:, None] + 1))
    return od_by_byte, projection


def _semivariance(left, right, paired):
    if not paired.any():
        return None
    differences = left[paired] - right[paired]
    return float(np.mean(differences**2) / 2)


def _shape_tensor(polygon):
    """Traceless, trace-normalized second moment of the filled physical contour."""
    vertices = np.array(polygon.exterior.coords)
    vertices -= vertices[0].copy()
    vertices /= np.abs(vertices).max()
    # Signed triangle integrals from Green's theorem work for concave and
    # clockwise rings. Center locally before taking second moments.
    x, y = vertices.T
    cross = x[:-1] * y[1:] - x[1:] * y[:-1]
    twice_area = math.fsum(cross)
    if twice_area == 0:
        raise ValueError("nuclear area moments are numerically unresolved")
    x -= np.dot(cross, x[:-1] + x[1:]) / (3 * twice_area)
    y -= np.dot(cross, y[:-1] + y[1:]) / (3 * twice_area)
    x0, x1 = x[:-1], x[1:]
    y0, y1 = y[:-1], y[1:]
    cross = x0 * y1 - x1 * y0
    xx = np.dot(cross, x0 * x0 + x0 * x1 + x1 * x1)
    yy = np.dot(cross, y0 * y0 + y0 * y1 + y1 * y1)
    twice_xy = np.dot(cross, (x0 + x1) * (y0 + y1) + x0 * y0 + x1 * y1)
    trace = xx + yy
    if trace == 0 or not np.isfinite([xx, yy, twice_xy]).all():
        raise ValueError("nuclear shape tensor is numerically unresolved")
    qxx, qxy = (xx - yy) / trace, twice_xy / trace
    if not math.hypot(qxx, qxy) <= 1 + 1e-12:
        raise ValueError("nuclear area moments do not define a physical shape tensor")
    return qxx, qxy


class NucleusMeasurements:
    def __init__(self, channels, scale_um, rgb, stain_vectors, white_rgb):
        units = _SHAPE_UNITS | _IMAGE_UNITS | {NEIGHBOR_DISTANCE: "um"}
        names = set()
        for channel in channels:
            name = channel.get("id")
            if name not in units or channel.get("kind") != "continuous":
                raise ValueError(
                    f"unsupported continuous QuPath measurement channel: {name!r}"
                )
            if channel.get("unit") != units[name] or name in names:
                raise ValueError(f"declare {name} once with unit {units[name]}")
            names.add(name)
        self.shapes = names.intersection(_SHAPE_UNITS)
        self.image_features = names.intersection(_IMAGE_UNITS)
        self.spacing = NEIGHBOR_DISTANCE in names
        self.scale_um = scale_um
        self.rgb = rgb
        self.remaining_pixels = 16_777_216
        if self.image_features:
            if (
                not isinstance(rgb, np.ndarray)
                or np.ma.isMaskedArray(rgb)
                or rgb.dtype != np.uint8
                or rgb.ndim != 3
                or rgb.shape[2] != 3
                or min(rgb.shape[:2]) == 0
            ):
                raise ValueError(
                    "he_rgb must be a nonempty height × width × 3 uint8 RGB array"
                )
            if rgb.shape[0] * rgb.shape[1] > self.remaining_pixels:
                raise ValueError("H&E ROI exceeds the 16777216-pixel limit")
            if self.image_features != {"nucleus_pixel_count"}:
                self.od, self.projection = _stain_projection(stain_vectors, white_rgb)
            elif stain_vectors is not None or white_rgb is not None:
                raise ValueError(
                    "stain calibration requires a stain measurement channel"
                )
        elif rgb is not None or stain_vectors is not None or white_rgb is not None:
            raise ValueError("H&E image inputs require an image measurement channel")

    def measure(self, polygon):
        values = {}
        if self.shapes:
            physical = scale(polygon, *self.scale_um, origin=(0, 0))
            area, perimeter = physical.area, physical.length
            if not (
                math.isfinite(area)
                and area > 0
                and math.isfinite(perimeter)
                and perimeter > 0
            ):
                raise ValueError(
                    "nuclear contour has invalid calibrated area or perimeter"
                )
            shape = {
                "nucleus_area_um2": area,
                "nucleus_perimeter_um": perimeter,
                "nucleus_circularity": 4 * math.pi * (math.sqrt(area) / perimeter) ** 2,
            }
            if "nucleus_solidity" in self.shapes:
                hull_area = physical.convex_hull.area
                if not math.isfinite(hull_area) or hull_area <= 0:
                    raise ValueError("nuclear convex hull has invalid calibrated area")
                shape["nucleus_solidity"] = area / hull_area
            if self.shapes.intersection(("nucleus_shape_qxx", "nucleus_shape_qxy")):
                shape["nucleus_shape_qxx"], shape["nucleus_shape_qxy"] = _shape_tensor(
                    physical
                )
            values.update((name, shape[name]) for name in self.shapes)
        if self.image_features:
            values.update(self._measure_pixels(polygon))
        return values

    def _measure_pixels(self, polygon):
        height, width = self.rgb.shape[:2]
        xmin, ymin, xmax, ymax = polygon.bounds
        if xmin < 0 or ymin < 0 or xmax > width or ymax > height:
            raise ValueError("nuclear contour lies outside the registered H&E ROI")
        x0, y0 = math.floor(xmin), math.floor(ymin)
        x1, y1 = math.ceil(xmax), math.ceil(ymax)
        pixels = (x1 - x0) * (y1 - y0)
        if pixels > 262_144 or pixels > self.remaining_pixels:
            raise ValueError("nuclear bounding boxes exceed the H&E pixel work limit")
        self.remaining_pixels -= pixels
        mask = shapely.intersects_xy(
            polygon, np.arange(x0, x1) + 0.5, np.arange(y0, y1)[:, None] + 0.5
        )
        count = int(mask.sum())
        values = dict.fromkeys(self.image_features)
        if "nucleus_pixel_count" in values:
            values["nucleus_pixel_count"] = count
        if not count or self.image_features == {"nucleus_pixel_count"}:
            return values
        rgb = self.rgb[y0:y1, x0:x1][mask]
        h, e, residual = (self.od[rgb, np.arange(3)] @ self.projection).T
        if "hematoxylin_mean_od" in values:
            values["hematoxylin_mean_od"] = float(h.mean())
        if "eosin_mean_od" in values:
            values["eosin_mean_od"] = float(e.mean())
        if "hematoxylin_sd_od" in values:
            values["hematoxylin_sd_od"] = float(h.std())
        if "he_residual_rms_od" in values:
            values["he_residual_rms_od"] = float(np.sqrt(np.mean(residual**2)))
        x_texture = "hematoxylin_semivariance_x_od2"
        y_texture = "hematoxylin_semivariance_y_od2"
        if x_texture in values or y_texture in values:
            field = np.zeros(mask.shape)
            field[mask] = h
            if x_texture in values:
                values[x_texture] = _semivariance(
                    field[:, :-1], field[:, 1:], mask[:, :-1] & mask[:, 1:]
                )
            if y_texture in values:
                values[y_texture] = _semivariance(
                    field[:-1], field[1:], mask[:-1] & mask[1:]
                )
        return values


def fragment_neighbor_distances(coordinates_um, window):
    """Nearest distinct annotation in the same connected observation-window polygon."""
    if window.get("type") != "MultiPolygon":
        raise ValueError(
            "nuclear spacing requires a MultiPolygon tissue fragment window"
        )
    pieces = window.get("coordinates")
    if (
        not pieces
        or len(pieces) > 4096
        or sum(len(ring) for piece in pieces for ring in piece) > 2_000_000
    ):
        raise ValueError(
            "nuclear spacing window exceeds the supported tissue fragment bounds"
        )
    if any(not piece for piece in pieces) or any(
        len(ring) < 4 or ring[0] != ring[-1] for piece in pieces for ring in piece
    ):
        raise ValueError("tissue fragments require closed polygon rings")
    geometry = shape(window)
    if geometry.is_empty or not geometry.is_valid or geometry.has_z:
        raise ValueError("nuclear spacing requires a valid 2D tissue fragment window")
    fragments = shapely.STRtree(geometry.geoms)
    points = shapely.points(coordinates_um)
    rows_by_fragment = defaultdict(list)
    for row, point in enumerate(points):
        matches = fragments.query(point, predicate="covered_by")
        if len(matches) != 1:
            raise ValueError(
                "each nuclear centroid must belong to exactly one tissue fragment"
            )
        rows_by_fragment[matches[0]].append(row)

    distances = [None] * len(points)
    xy = np.asarray(coordinates_um)
    for rows in rows_by_fragment.values():
        if len(rows) == 1:
            continue
        # GEOS's exclusive search skips *all* equal geometries. Distinct annotations
        # at the same centroid really are each other's nearest neighbors at distance 0.
        unique, inverse, counts = np.unique(
            xy[rows], axis=0, return_inverse=True, return_counts=True
        )
        nearest = np.zeros(len(unique))
        singles = counts == 1
        if singles.any():
            sites = shapely.points(unique)
            pairs, d = shapely.STRtree(sites).query_nearest(
                sites[singles], exclusive=True, all_matches=False, return_distance=True
            )
            if len(d) != int(singles.sum()) or not np.isfinite(d).all():
                raise ValueError(
                    "nuclear neighbor distance is unresolved in the calibrated frame"
                )
            nearest[np.flatnonzero(singles)[pairs[0]]] = d
        for row, distance in zip(rows, nearest[inverse.reshape(-1)], strict=True):
            distances[row] = float(distance)
    return distances
