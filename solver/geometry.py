"""Pinhole projection and pixel-center depth tests for ground-based traffic proxies.

World coordinates and distances are in metres, with +z up. An image is indexed
as [row, column]; its top-left pixel is sampled at image coordinates (0.5, 0.5).
"""

from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass(frozen=True)
class Pose:
    position: tuple[float, float, float]
    target: tuple[float, float, float]
    hfov_deg: float


@dataclass(frozen=True)
class Body:
    """Ground footprint centered at (x, y); heading is counterclockwise from +x."""

    label: str
    kind: str
    x: float
    y: float
    width: float  # diameter of a person, lateral size of a vehicle
    length: float  # vehicle dimension parallel to heading; unused for a person
    height: float
    heading_deg: float = 0.0


@dataclass
class RenderResult:
    owner: np.ndarray  # [height, width], body index, or -1 for background
    solo: np.ndarray  # in-frame pixels hit by each body viewed on its own
    visible: np.ndarray  # pixels owned by each body in the full scene
    bounds: np.ndarray  # solo [left, top, right, bottom), all -1 if empty
    fully_in_frame: np.ndarray  # continuous whole-shape containment in the frustum


def _camera(pose, width, height):
    if width <= 0 or height <= 0 or not 0 < pose.hfov_deg < 180:
        raise ValueError("Positive image dimensions and a horizontal FOV in (0, 180) are required")
    eye = np.asarray(pose.position, dtype=float)
    forward = np.asarray(pose.target, dtype=float) - eye
    distance = np.linalg.norm(forward)
    if not np.isfinite(distance) or distance < 1e-10:
        raise ValueError("Camera and target must be distinct finite 3D points")
    forward /= distance
    right = np.array([forward[1], -forward[0], 0.0])
    horizontal = np.linalg.norm(right)
    right = right / horizontal if horizontal > 1e-10 else np.array([1.0, 0.0, 0.0])
    up = np.cross(right, forward)
    focal = width / (2 * np.tan(np.deg2rad(pose.hfov_deg) / 2))
    return eye, forward, right, up, focal


def _pixels(points, camera, width, height):
    eye, forward, right, up, focal = camera
    offset = np.asarray(points, dtype=float) - eye
    depth = offset @ forward
    scale = np.divide(focal, depth, out=np.full_like(depth, np.nan), where=depth > 0)
    pixels = np.stack([width / 2 + (offset @ right) * scale,
                       height / 2 - (offset @ up) * scale], axis=-1)
    return pixels, depth


def project(points, pose, width, height):
    """Return continuous pixel coordinates (..., 2) and signed forward depth (...).

    Points on or behind the eye plane have NaN pixel coordinates. Points in
    front may project outside the image, which is useful for coverage tests.
    """
    return _pixels(points, _camera(pose, width, height), width, height)


def _slab(origin, direction, half_size):
    """Ray-parameter interval inside one symmetric slab, including parallel rays."""
    parallel = np.abs(direction) < 1e-14
    divisor = np.where(parallel, 1.0, direction)
    a = (-half_size - origin) / divisor
    b = (half_size - origin) / divisor
    inside = abs(origin) <= half_size
    lo = np.where(parallel, -np.inf if inside else np.inf, np.minimum(a, b))
    hi = np.where(parallel, np.inf if inside else -np.inf, np.maximum(a, b))
    return lo, hi


def _solid_depth(body, relative_eye, directions, along, lateral):
    height_half = body.height / 2
    lo, hi = _slab(relative_eye[2], directions[..., 2], height_half)
    if body.kind == "person":
        # The finite cylinder is the intersection of a vertical slab and a disk
        # extruded along z. This tests both the curved wall and the flat caps.
        xy = directions[..., :2]
        a = np.sum(xy * xy, axis=-1)
        b = xy @ relative_eye[:2]
        c = relative_eye[:2] @ relative_eye[:2] - (body.width / 2) ** 2
        disc = b * b - a * c
        parallel = a < 1e-20
        root = np.sqrt(np.maximum(disc, 0))
        divisor = np.where(parallel, 1.0, a)
        entry = np.where(parallel, -np.inf, (-b - root) / divisor)
        exit_ = np.where(parallel, np.inf, (-b + root) / divisor)
        misses_disk = np.where(parallel, c > 0, disc < 0)
        lo = np.where(misses_disk, np.inf, np.maximum(lo, entry))
        hi = np.minimum(hi, exit_)
    else:
        for axis, half_size in ((along, body.length / 2), (lateral, body.width / 2)):
            entry, exit_ = _slab(relative_eye @ axis, directions @ axis, half_size)
            lo = np.maximum(lo, entry)
            hi = np.minimum(hi, exit_)
    first_hit = np.where(lo > 0, lo, hi)
    return np.where((hi >= lo) & (first_hit > 0), first_hit, np.inf)


_CORNER_SIGNS = np.array(list(product((-1.0, 1.0), repeat=3)))


def render(bodies, pose, width, height):
    """Render first surface intersections, plus each body's unobstructed footprint.

    The same pixel-center sampling is used for solo and visible areas. For a
    clipped body the solo count only covers the in-frame area; fully_in_frame
    distinguishes such cases. An invisible or offscreen body may have zero
    visible pixels. Empty and completely hidden silhouettes are distinguished
    by their solo counts. Input order breaks exact surface-depth ties.
    """
    bodies = list(bodies)
    camera = _camera(pose, width, height)
    eye, forward, right, up, focal = camera
    tan_x, tan_y = width / (2 * focal), height / (2 * focal)
    planes = np.array([forward,
                       tan_x * forward + right, tan_x * forward - right,
                       tan_y * forward + up, tan_y * forward - up])
    nearest = np.full((height, width), np.inf)
    owner = np.full((height, width), -1, dtype=np.int32)
    solo = np.zeros(len(bodies), dtype=np.int64)
    bounds = np.full((len(bodies), 4), -1, dtype=int)
    full = np.zeros(len(bodies), dtype=bool)

    for i, body in enumerate(bodies):
        if body.kind not in ("person", "vehicle"):
            raise ValueError(f"Unknown body kind: {body.kind}")
        if not np.all(np.isfinite([body.x, body.y, body.width, body.length,
                                   body.height, body.heading_deg])):
            raise ValueError(f"Non-finite coordinates or dimensions: {body.label}")
        if min(body.width, body.height) <= 0 or (body.kind == "vehicle" and body.length <= 0):
            raise ValueError(f"Invalid body dimensions: {body.label}")
        center = np.array([body.x, body.y, body.height / 2])
        angle = np.deg2rad(body.heading_deg) if body.kind == "vehicle" else 0.0
        along = np.array([np.cos(angle), np.sin(angle), 0.0])
        lateral = np.array([-np.sin(angle), np.cos(angle), 0.0])
        half_length = (body.length if body.kind == "vehicle" else body.width) / 2
        axes = np.array([along * half_length, lateral * body.width / 2,
                         [0.0, 0.0, body.height / 2]])
        if body.kind == "person":
            support = (np.linalg.norm(planes[:, :2], axis=1) * body.width / 2
                       + np.abs(planes[:, 2]) * body.height / 2)
        else:
            support = np.abs(planes @ axes.T).sum(axis=1)
        plane_dist = planes @ (center - eye)
        full[i] = np.all(plane_dist >= support - 1e-10) and plane_dist[0] > support[0]
        if np.any(plane_dist < -support):
            continue

        # Evaluate only the conservative projection of the enclosing box. If the
        # box straddles the eye plane, the projection can be unbounded.
        corners = center + _CORNER_SIGNS @ axes
        pixels, depth = _pixels(corners, camera, width, height)
        left, top, right_edge, bottom = 0, 0, width, height
        if np.all(depth > 0):
            left, top = np.floor(np.clip(pixels.min(axis=0), [0, 0], [width, height])).astype(int)
            right_edge, bottom = np.ceil(np.clip(pixels.max(axis=0), [0, 0], [width, height])).astype(int)
        if left >= right_edge or top >= bottom:
            continue
        xs = (np.arange(left, right_edge) + 0.5 - width / 2) / focal
        ys = (np.arange(top, bottom) + 0.5 - height / 2) / focal
        directions = forward + xs[None, :, None] * right - ys[:, None, None] * up
        distances = _solid_depth(body, eye - center, directions, along, lateral)
        hit = np.isfinite(distances)
        solo[i] = np.count_nonzero(hit)
        if not solo[i]:
            continue
        rows, cols = np.nonzero(hit)
        bounds[i] = [left + cols.min(), top + rows.min(),
                     left + cols.max() + 1, top + rows.max() + 1]
        region = np.s_[top:bottom, left:right_edge]
        closer = distances < nearest[region]
        np.copyto(nearest[region], distances, where=closer)
        np.copyto(owner[region], i, where=closer)

    visible = np.bincount(owner[owner >= 0], minlength=len(bodies))
    return RenderResult(owner, solo, visible, bounds, full)
