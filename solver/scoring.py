"""Pixel scoring and five-parameter neighbourhoods used in the campus study."""
from dataclasses import dataclass, replace
from math import atan, degrees, radians, tan
import math

import numpy as np

from geometry import Pose, project, render

WIDTH, HEIGHT = 384, 216
RASTERS = {"primary": (384, 216), "holdout": (384, 216), "double": (768, 432)}
TOL = 1e-12



def unclipped_area(body, pose, width, height):
    """Increase the sensor extent at unchanged focal length and pixel density."""
    # Odd factors keep original pixel centers aligned with the extended sensor.
    for scale in (3, 7, 15):
        wide_hfov = degrees(2 * atan(scale * tan(radians(pose.hfov_deg / 2))))
        wide_pose = replace(pose, hfov_deg=wide_hfov)
        wide = render([body], wide_pose, width * scale, height * scale)
        if wide.fully_in_frame[0] and wide.solo[0] > 0:
            return int(wide.solo[0])
    raise ValueError(f"Cannot bound projection of {body.label} at {pose.position}; "
                     "check near-plane intersection or dimensions.")


def visibility(rows, pose, width=WIDTH, height=HEIGHT):
    """Each body observation has equal weight within its class, then each class weighs 1/2."""
    totals = {"person": [], "vehicle": []}
    for _, bodies in rows:
        image = render(bodies, pose, width, height)
        for i, body in enumerate(bodies):
            solo = int(image.solo[i])
            if not solo:
                # Numerical support can be empty, e.g. a fully cropped target.
                # Preserve the existing visibility convention; keep its loss separate.
                totals[body.kind].append((0.,0.,0.,1.))
                continue
            total = solo if image.fully_in_frame[i] else unclipped_area(body,pose,width,height)
            visible = int(image.visible[i])
            totals[body.kind].append((visible/total, (solo-visible)/total, (total-solo)/total, 0.))
    if any(not values for values in totals.values()):
        raise ValueError("Both pedestrians and motor vehicles are required for independent scoring.")
    means = {kind:np.mean(values,axis=0) for kind,values in totals.items()}
    vis, occluded, cropped, no_pixels = (means["person"]+means["vehicle"])/2
    return dict(score=float(vis),person=float(means["person"][0]),vehicle=float(means["vehicle"][0]),
                modelOcclusionLoss=float(occluded),cropLoss=float(cropped),zeroSupportLoss=float(no_pixels))


@dataclass(frozen=True)
class Trial:
    position: tuple
    yaw: float
    pitch: float

    def camera(self):
        x, y, z = self.position
        horizontal = math.radians(self.yaw)
        down = math.radians(self.pitch)
        aim = (x + 12 * math.sin(horizontal), y + 12 * math.cos(horizontal),
               z - 12 * math.tan(down))
        return Pose(self.position, aim, 90.)

    def record(self):
        optical = self.camera()
        return dict(position=list(self.position), yawRightDeg=self.yaw, pitchDownDeg=self.pitch,
                    target=list(optical.target), hfovDeg=optical.hfov_deg)


def trial_at_point(position, target):
    x, y, z = np.asarray(target) - position
    return Trial(position, math.degrees(math.atan2(x, y)),
                 math.degrees(math.atan2(-z, math.hypot(x, y))))


def coverage(trial, landmarks):
    width, height = RASTERS["primary"]
    uv, depth = project(landmarks, trial.camera(), width, height)
    inside = ((depth > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < width) &
              (uv[:, 1] >= 0) & (uv[:, 1] < height))
    return int(np.count_nonzero(inside))


def vector(trial):
    return np.array([*trial.position, trial.yaw, trial.pitch], dtype=float)


def from_vector(numbers):
    x, y, z, yaw, pitch = (round(float(value), 8) for value in numbers)
    return Trial((x, y, z), yaw, pitch)


def allowed(trial, domain):
    low, high, hull, rear_bound = domain
    point = vector(trial)
    if np.any(point < low - TOL) or np.any(point > high + TOL):
        return False
    # Extensions are directly behind a previously reviewed point at the rear edge.
    anchor = np.array([point[0], max(point[1], rear_bound)])
    return bool(np.all(hull.equations[:, :2] @ anchor + hull.equations[:, 2] <= 1e-8))


def neighbours(current, displacement, step, domain):
    origin = vector(current)
    low, high, _, _ = domain
    target = current.camera().target
    trials = set()
    for axis, delta in enumerate(step):
        for sign in (-1, 1):
            candidate = origin.copy()
            candidate[axis] = np.clip(origin[axis] + sign * delta, low[axis], high[axis])
            fixed_direction = from_vector(candidate)
            trials.add(fixed_direction)
            if axis < 3 and fixed_direction.position != current.position:
                aimed = trial_at_point(fixed_direction.position, target)
                trials.add(from_vector(vector(aimed)))
    if displacement is not None:
        trials.add(from_vector(np.clip(origin + displacement, low, high)))
    trials.discard(current)
    return sorted(trials, key=lambda t: tuple(vector(t)))


def feasible(metrics, limits):
    return (metrics["score"] + TOL >= limits["score"]
            and metrics["cropLoss"] <= limits["cropLoss"] + TOL
            and metrics["zeroSupportLoss"] <= TOL)


def obj(metrics):
    return (metrics["modelOcclusionLoss"], -metrics["score"])


def changes(reference, metrics):
    return {split: {
        "visibilityGainPp": 100 * (row["score"] - reference[split]["score"]),
        "occlusionReductionPp": 100 * (reference[split]["modelOcclusionLoss"] - row["modelOcclusionLoss"]),
        "cropReductionPp": 100 * (reference[split]["cropLoss"] - row["cropLoss"]),
    } for split, row in metrics.items()}
