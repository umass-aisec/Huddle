"""How readable a printed panel is from a camera: projected letter height and the unoccluded fraction. Pure numpy.

The letter size follows primitives.label_texture exactly (same margins and fit), so the estimate matches the
rendered texture. Visibility samples a grid of points on the panel, projects them, and checks the instance mask.
"""
import math

import numpy as np

from primitives import look_at_c2w

CAP_HEIGHT_EM = 0.73            # DejaVu Sans Mono capital height, as a fraction of the font size
ADVANCE_EM = 0.62               # its character advance (label_texture fits lines with the same value)


def panel_frames(cfg):
    """{panel name: (centre, local_to_world 3x3, width, height)} for every config panel and floor parking label."""
    from scene_builder import parking_label_size, parking_yaw
    out = {}
    for p in cfg["panels"]:
        out[p["name"]] = (np.array(p["position"], float), _rot(p.get("yaw", 0), p.get("pitch", 0)), p["size"][0], p["size"][1])
    for name, (x, y) in cfg["custom"]["parking_spots"].items():
        out[f"parking_{name}"] = (np.array([x, y, 0.008]), _rot(parking_yaw(cfg, y), -90), *parking_label_size(cfg, name))
    return out


def _rot(yaw_deg, pitch_deg):
    a, b = math.radians(yaw_deg), math.radians(pitch_deg)
    rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    return rz @ rx


def font_fraction(lines, width_m, height_m):
    """Font size as a fraction of the panel height, as label_texture lays the text out."""
    h = 1024
    w = max(64, round(h * width_m / height_m))
    margin_x, margin_y = max(12, w // 24), h // 14
    longest = max(1, max(len(s) for s in lines))
    size = min((h - 2 * margin_y) / (len(lines) * 1.3), (w - 2 * margin_x) / (longest * 0.62))
    return max(8, int(size)) / h


class Camera:
    def __init__(self, eye, target, focal_mm, render):
        self.width, self.height = render["width"], render["height"]
        self.f = focal_mm / render["aperture_mm"] * self.width
        self.w2c = np.linalg.inv(look_at_c2w(eye, target))

    def project(self, point):
        p = self.w2c @ np.append(point, 1.0)
        if p[2] >= -1e-6:                              # behind the camera (it looks along -Z)
            return None
        return np.array([self.width / 2 + self.f * p[0] / -p[2], self.height / 2 - self.f * p[1] / -p[2]])


def measure(frame, lines, cam, mask=None):
    """{cap_height_px, char_width_px, visible_fraction, in_view} for one panel; ``mask`` = boolean image of the panel's
    pixels. The character width drops to almost nothing when a panel is seen edge-on, while the cap height does not."""
    centre, rot, w, h = frame
    world = lambda u, v: centre + rot @ np.array([u * w, 0.0, v * h])          # u, v in [-0.5, 0.5]
    font = font_fraction(lines, w, h)
    cap = font * CAP_HEIGHT_EM
    a, b = cam.project(world(0, -cap / 2)), cam.project(world(0, cap / 2))
    cap_px = float(np.linalg.norm(a - b)) if a is not None and b is not None else 0.0
    adv = font * ADVANCE_EM * h / w                                              # one character, as a fraction of w
    a, b = cam.project(world(-adv / 2, 0)), cam.project(world(adv / 2, 0))
    char_px = float(np.linalg.norm(a - b)) if a is not None and b is not None else 0.0
    samples, inside, seen = 0, 0, 0
    for u in np.linspace(-0.45, 0.45, 12):
        for v in np.linspace(-0.45, 0.45, 12):
            samples += 1
            xy = cam.project(world(u, v))
            if xy is None:
                continue
            x, y = int(round(xy[0])), int(round(xy[1]))
            if 0 <= x < cam.width and 0 <= y < cam.height:
                inside += 1
                if mask is not None and mask[y, x]:
                    seen += 1
    frac = (seen / samples) if mask is not None else (inside / samples)
    return {"cap_height_px": round(cap_px, 1), "char_width_px": round(char_px, 1), "visible_fraction": round(frac, 3), "in_view_fraction": round(inside / samples, 3)}


def is_leak(m, thresholds):
    """A case document a view is not meant to show leaks when it is even marginally legible there."""
    return (m["cap_height_px"] >= thresholds["leak_min_cap_height_px"]
            and m["char_width_px"] >= thresholds["leak_min_char_width_px"]
            and m["visible_fraction"] >= thresholds["leak_min_visible_fraction"])
