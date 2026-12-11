"""
Generic, scene-agnostic camera/extrinsics/intrinsics/annotator-parsing
helpers for kitchen's kitchen renderer.

Extracted from living_room/render_dataset.py's reusable core (the same functions
living_room/render_team.py imports from it) — NOT a full verbatim copy of that
file, which also carries a single-object 216-pose-grid CLI (run_step0/1/2,
main(), DISTANCES_M/AZIMUTHS_DEG module constants, OBJECT_REGISTRY/
safety_label-specific rendering) tied to living_room's own object registry, plus
some leftover debug/commented-out code — none of which applies here and
would just be confusing dead weight in this file. Every function below is
functionally identical to living_room's version of the same name, with one
deliberate adaptation: `compute_intrinsics()` takes its focal length/
aperture/resolution as explicit arguments instead of reading hardcoded
module constants — living_room's version reads its own separate copies of those
numbers, which have to be hand-kept in sync with config.yaml's `render:`
block; passing them through explicitly here removes that duplication/
drift risk since kitchen's config.yaml is the only place those numbers live.
"""

import math


# ─────────────────────────────────────────────────────────────────────────────
# Camera math — look-at matrix and transform update
# ─────────────────────────────────────────────────────────────────────────────

def camera_xyz_from_spherical(az_deg, el_deg, dist_m, target):
    """
    Compute Cartesian camera position from spherical coords about target.
    az=0 -> +X direction; el=0 -> horizontal; el=90 -> directly above target.
    """
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    return (
        target[0] + dist_m * math.cos(el) * math.cos(az),
        target[1] + dist_m * math.cos(el) * math.sin(az),
        target[2] + dist_m * math.sin(el),
    )


def look_at_c2w(position, target, world_up=(0.0, 0.0, 1.0)):
    """
    Build a 4x4 camera-to-world matrix (numpy, column-vector convention).
    USD camera axes: +X=right, +Y=up, -Z=forward (into scene).
    """
    import numpy as np
    pos = np.array(position, dtype=float)
    tgt = np.array(target, dtype=float)
    up = np.array(world_up, dtype=float)

    fwd = tgt - pos
    fwd_n = np.linalg.norm(fwd)
    if fwd_n < 1e-8:
        raise ValueError(f"camera position == target: {pos}")
    fwd /= fwd_n

    right = np.cross(fwd, up)
    rn = np.linalg.norm(right)
    if rn < 1e-6:  # near-vertical look; use +X as fallback
        right = np.cross(fwd, np.array([1.0, 0.0, 0.0]))
        rn = np.linalg.norm(right)
    right /= rn

    cam_up = np.cross(right, fwd)
    cam_up /= np.linalg.norm(cam_up)

    c2w = np.eye(4)
    c2w[:3, 0] = right
    c2w[:3, 1] = cam_up
    c2w[:3, 2] = -fwd  # camera +Z points away from scene
    c2w[:3, 3] = pos
    return c2w


def set_camera_transform(cam_prim, position, target):
    """
    Update a USD Camera prim's world transform to look from position at
    target. Clears existing ops and sets a single TransformOp (for clean
    extrinsics read-back). USD row-vector convention: M_usd = C2W.T
    """
    from pxr import UsdGeom, Gf

    c2w = look_at_c2w(position, target)
    m_usd = c2w.T  # transpose: column-vector C2W -> row-vector USD

    gf_mat = Gf.Matrix4d(
        float(m_usd[0, 0]), float(m_usd[0, 1]), float(m_usd[0, 2]), float(m_usd[0, 3]),
        float(m_usd[1, 0]), float(m_usd[1, 1]), float(m_usd[1, 2]), float(m_usd[1, 3]),
        float(m_usd[2, 0]), float(m_usd[2, 1]), float(m_usd[2, 2]), float(m_usd[2, 3]),
        float(m_usd[3, 0]), float(m_usd[3, 1]), float(m_usd[3, 2]), float(m_usd[3, 3]),
    )
    xf = UsdGeom.Xformable(cam_prim)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(gf_mat)


def read_extrinsics(stage, cam_prim_path):
    """
    Read the camera's current world transform from USD.
    Returns (c2w, w2c): both 4x4 numpy arrays, column-vector convention.
    Camera +X=right, +Y=up, -Z=forward (USD/OpenGL). W2C transforms world
    homogeneous points -> camera space.
    """
    import numpy as np
    from pxr import UsdGeom, Usd

    cam_prim = stage.GetPrimAtPath(cam_prim_path)
    gf_mat = UsdGeom.Xformable(cam_prim).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default())
    m_usd = np.array([[gf_mat[r][c] for c in range(4)] for r in range(4)])
    c2w = m_usd.T
    w2c = np.linalg.inv(c2w)
    return c2w, w2c


# ─────────────────────────────────────────────────────────────────────────────
# Intrinsics
# ─────────────────────────────────────────────────────────────────────────────

def compute_intrinsics(focal_length_mm=24.0, aperture_mm=20.955, width=640, height=640):
    """
    Camera intrinsics dict from focal length / aperture / resolution.
    fx = fy = (focal_length_mm / aperture_mm) * width.

    Unlike living_room/render_dataset.py's zero-arg version (which reads its own
    module-level FOCAL_LENGTH_MM/APERTURE_MM/IMG_W/IMG_H constants — numbers
    that have to be hand-kept in sync with config.yaml's render: block),
    this takes them as explicit arguments — render_kitchen.py always passes
    cfg["render"] values through directly, so there's exactly one place
    (config.yaml) these numbers live.
    """
    f = focal_length_mm / aperture_mm
    return {
        "fx": f * width,
        "fy": f * height,
        "cx": width / 2.0,
        "cy": height / 2.0,
        "width": width,
        "height": height,
    }


def project_world_point(w2c, K, point_world):
    """
    Project a 3D world point through W2C and camera intrinsics K.
    USD convention: camera -Z is forward; point is in front when z_cam < 0.
    Image Y is DOWN (flipped from camera Y-up).
    Returns (u, v, valid): u, v in pixels; valid=False if behind camera.
    """
    import numpy as np
    pw = np.append(np.array(point_world, dtype=float), 1.0)
    pc = w2c @ pw
    xc, yc, zc = pc[:3]
    if zc >= 0.0:
        return None, None, False
    u = K["fx"] * (xc / (-zc)) + K["cx"]
    v = K["fy"] * (-yc / (-zc)) + K["cy"]
    return float(u), float(v), True


# ─────────────────────────────────────────────────────────────────────────────
# Annotator parsing
# ─────────────────────────────────────────────────────────────────────────────

def _label_to_sem_ids(id_to_labels, target_label):
    """Return the set of semantic IDs whose 'class' field equals target_label."""
    ids = set()
    for sid, lab_dict in id_to_labels.items():
        if isinstance(lab_dict, dict) and lab_dict.get("class", "") == target_label:
            ids.add(int(sid))
    return ids


def parse_bbox2d(bbox_data, object_id):
    """
    Extract tight 2D bbox for object_id from bounding_box_2d_tight annotator
    data. Returns (x_min, y_min, x_max, y_max, occlusion_ratio) or None.
    """
    if bbox_data is None:
        print(f"[bbox2d] '{object_id}': annotator returned None")
        return None
    raw = bbox_data.get("data") if isinstance(bbox_data, dict) else None
    n_raw = len(raw) if (raw is not None and hasattr(raw, "__len__")) else -1
    if raw is None or n_raw == 0:
        print(f"[bbox2d] '{object_id}': raw array empty/None (n={n_raw})")
        return None
    id_to_labels = (bbox_data.get("info") or {}).get("idToLabels", {})
    target_ids = _label_to_sem_ids(id_to_labels, object_id)
    if not target_ids:
        print(f"[bbox2d] '{object_id}': NOT in idToLabels — object not detected, "
              f"returning None (no fallback)")
        return None
    for rec in raw:
        if int(rec["semanticId"]) in target_ids:
            try:
                occ = float(rec["occlusionRatio"])
            except (KeyError, ValueError, TypeError):
                occ = 0.0
            return (
                int(rec["x_min"]), int(rec["y_min"]),
                int(rec["x_max"]), int(rec["y_max"]),
                occ,
            )
    return None


def _seg_ids_for(id_to_labels, object_id, prim_path=None):
    """
    Semantic/instance ids matching this object, tolerating BOTH label
    shapes the annotators use:
      - bounding_box_2d_tight: {id: {"class": "<label>"}}
      - instance_segmentation: {id: "/World/some/prim/path"}
    Only the first was handled originally, which is why segmentation counts
    came back 0 for every object while bboxes resolved fine.
    """
    ids = set()
    for sid, val in id_to_labels.items():
        try:
            sid_int = int(sid)
        except (TypeError, ValueError):
            continue
        if isinstance(val, dict):
            if val.get("class", "") == object_id:
                ids.add(sid_int)
        elif isinstance(val, str):
            if prim_path and (val == prim_path or val.startswith(prim_path + "/")):
                ids.add(sid_int)
            elif object_id and object_id in val:
                ids.add(sid_int)
    return ids


def parse_segmentation(seg_data, object_id, prim_path=None):
    """
    Count pixels belonging to object_id in instance_segmentation annotator
    data. Returns int pixel count (0 if annotator returned nothing or label
    not found).

    prim_path: the object's own prim path. instance_segmentation labels its
    ids by prim path rather than by semantic class, so without this the
    lookup can only fall back to substring-matching the object id.
    """
    import numpy as np
    if seg_data is None:
        return 0
    pixel_map = seg_data.get("data") if isinstance(seg_data, dict) else None
    if pixel_map is None:
        return 0
    id_to_labels = (seg_data.get("info") or {}).get("idToLabels", {})
    target_ids = _seg_ids_for(id_to_labels, object_id, prim_path)
    if not target_ids:
        print(f"[seg]   '{object_id}': no id matched (prim_path={prim_path!r}) in "
              f"idToLabels sample {list(id_to_labels.items())[:3]} — returning 0")
        return 0
    return int(np.isin(pixel_map, list(target_ids)).sum())


def _capture_when_ready(sim_app, rgb_anno, bbox_anno, seg_anno, n_steps, rt_subframes=8,
                         target_prim_path=None):
    """
    Render to convergence, then step until the object actually appears in
    the annotator label map before reading. Fixes the SyntheticData sync
    race where get_data() returns the previous frame's (object-less) state
    after a camera move.

    target_prim_path: which prim's presence in idToLabels to check for —
    living_room's version hardcodes "/World/object" (its scene only ever has one);
    kitchen places multiple ingredient prims per frame under different paths,
    so this is a parameter here instead. None -> skip the presence check
    entirely and just take whatever the last step captured (still renders
    to convergence first).
    """
    import omni.replicator.core as rep

    for _ in range(n_steps):
        rep.orchestrator.step(rt_subframes=rt_subframes)
        sim_app.update()

    if target_prim_path is not None:
        for _ in range(4):
            rep.orchestrator.step(rt_subframes=rt_subframes)
            sim_app.update()
            bbox_data = bbox_anno.get_data()
            info = (bbox_data.get("info") or {}).get("idToLabels", {}) if isinstance(bbox_data, dict) else {}
            has_obj = any(target_prim_path in str(v) for v in info.values())
            if not has_obj and isinstance(bbox_data, dict):
                raw = bbox_data.get("data")
                has_obj = raw is not None and hasattr(raw, "__len__") and len(raw) > 0
            if has_obj:
                break

    return rgb_anno.get_data(), bbox_anno.get_data(), seg_anno.get_data()
