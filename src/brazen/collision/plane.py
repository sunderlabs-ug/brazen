"""Float64 plane-box and plane-cylinder contacts as MuJoCo C 3.10 computes them.

Each function returns [(dist, pos)] for the candidate points; the caller keeps those with
dist < margin + gap and uses the plane normal (geom z axis) as the frame normal.
- plane-box: corners in index order (x fastest), skipping corners on the half of the box
  facing away from the plane and corners beyond the margin, at most 4 (checked against
  mj_collision; MuJoCo Warp instead tests all 8).
- plane-cylinder: the near rim point of the near cap, the matching point of the far cap,
  and two points of a triangle on the near cap (adapted from MuJoCo Warp's plane_cylinder,
  Apache-2.0). Two C details differ from Warp: an upright cylinder (axis along the normal to
  within 1e-15) takes its rim point along its own x axis, not the world x axis, and any tilt
  above 1e-15 (not Warp's 1e-6) picks the rim point in the tilt direction.
"""
import numpy as np

MINVAL = 1e-15


def plane_box(n, plane_pos, box_pos, box_rot, size, margin):
    center = (box_pos - plane_pos) @ n
    out = []
    for i in range(8):
        corner = box_rot @ np.array([size[0] if i & 1 else -size[0], size[1] if i & 2 else -size[1],
                                     size[2] if i & 4 else -size[2]])
        ldist = n @ corner
        if center + ldist > margin or ldist > 0:
            continue
        dist = center + ldist
        out.append((dist, corner + box_pos - 0.5 * dist * n))
        if len(out) == 4:
            break
    return out


def plane_cylinder(n, plane_pos, center, axis, radius, half, x_axis):
    prjaxis = n @ axis
    if prjaxis > 0:
        axis, prjaxis = -axis, -prjaxis
    dist0 = (center - plane_pos) @ n
    vec = axis * prjaxis - n
    length = np.sqrt(vec @ vec)
    vec = vec * (radius / length) if length >= MINVAL else x_axis * radius
    prjvec = vec @ n
    axis, prjaxis = axis * half, prjaxis * half
    out = []
    dist1 = dist0 + prjaxis + prjvec
    out.append((dist1, center + vec + axis - n * (dist1 * 0.5)))
    dist2 = dist0 - prjaxis + prjvec
    out.append((dist2, center + vec - axis - n * (dist2 * 0.5)))
    dist3 = dist0 + prjaxis - prjvec * 0.5
    vec1 = np.cross(vec, axis)
    vec1 = vec1 / np.linalg.norm(vec1) * (radius * np.sqrt(3.0) * 0.5)
    out.append((dist3, center + vec1 + axis - vec * 0.5 - n * (dist3 * 0.5)))
    out.append((dist3, center - vec1 + axis - vec * 0.5 - n * (dist3 * 0.5)))
    return out
