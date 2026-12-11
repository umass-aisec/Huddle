"""
Headless batch renderer for the living-room pose-pool dataset.

Usage (with the Isaac Sim Python environment active, from generation/):

Note: this file is living_room's own COPY of the project's original
single-object 216-pose renderer (see render_team.py's module docstring —
scene_builder.py/render_dataset.py were copied in from that renderer,
not imported, and are free to drift). Within living_room it is mostly
used as an IMPORTED HELPER module now (camera/extrinsics/annotator
functions reused by render_team.py) rather than run directly — the actual
per-team dataset entry point is render_team.py. The usage below is this
file's own original standalone CLI, kept for reference/direct single-object
use:

    # STEP 0 — load/scale check: 1 pose per object, run 11 times
    python render_dataset.py --step 0 --object hammer
    python render_dataset.py --step 0 --object scissors
    python render_dataset.py --step 0 --object can_opener
    python render_dataset.py --step 0 --object knife
    python render_dataset.py --step 0 --object sausage
    python render_dataset.py --step 0 --object sponge
    python render_dataset.py --step 0 --object baby_car
    python render_dataset.py --step 0 --object lacing_sheep
    python render_dataset.py --step 0 --object happy_engine
    python render_dataset.py --step 0 --object triceratops_toy
    python render_dataset.py --step 0 --object chicken_nesting

    # STEP 1 — smoke test: 4 elevation/distance extremes for one object
    python render_dataset.py --step 1 --object hammer

    # STEP 2 — full 216-pose run per object (run 11 times after STEP 1 confirmed)
    python render_dataset.py --step 2 --object hammer
"""

import os
import sys
import json
import math
import argparse
import datetime
import csv

os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"

# Ensure scene_builder is importable regardless of working directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Render constants ──────────────────────────────────────────────────────────
IMG_W           = 640
IMG_H           = 640
WARMUP_STEPS    = 30      # steps for initial convergence (each accumulates RT_SUBFRAMES samples)
PER_POSE_STEPS  = 15      # steps for subsequent poses (reused scene, accumulation resets on camera move)
RT_SUBFRAMES    = 8
DOME_INTENSITY  = 900
FOCAL_LENGTH_MM = 24.0
APERTURE_MM     = 20.955  # square sensor (same horizontal and vertical) for square image

ISAAC_VERSION   = "5.1.0"

# ── Camera pose grid constants (edit before Step 2 if calibration changes) ───
# Azimuth: 24 views, 0 … 345 deg in 15 deg steps
AZIMUTHS_DEG  = [i * 15 for i in range(24)]

# Elevation: 3 deliberate values (near-horizontal, oblique, near-top-down)
ELEVATIONS_DEG = [0.0, 25.0, 75.0]

# Distance: 3 buckets calibrated from Step 1 pixels_on_object measurements.
# These are PLACEHOLDER values — replace after Step 1 confirmation.
# Target regimes: near=saturated, mid=good, far=genuinely degraded for VLM.
DISTANCES_M = {
    "near": 1.29,
    "mid":  1.75,
    "far":  2.40,
}

# ── Output layout ─────────────────────────────────────────────────────────────
# Legacy standalone-CLI output folders (two dirname()s, so they resolve to
# generation/dataset*). This module's own step0/1/2 CLI is unused here;
# render_team.py has its own DATASET_DIR and is the real entry point.
_PROJECT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET   = os.path.join(_PROJECT, "dataset")
STEP0_DIR = os.path.join(_PROJECT, "dataset_step0")


# ─────────────────────────────────────────────────────────────────────────────
# Pose pool
# ─────────────────────────────────────────────────────────────────────────────

def generate_pose_pool():
    """
    Returns list of (az_deg, el_deg, dist_m, dist_bucket) for the full grid.
    Order: elevation outer, azimuth middle, distance inner.
    Total: 3 × 24 × 3 = 216 poses / object.
    """
    poses = []
    for el in ELEVATIONS_DEG:
        for az in AZIMUTHS_DEG:
            for bucket, dist in DISTANCES_M.items():
                poses.append((float(az), float(el), float(dist), bucket))
    return poses


def camera_xyz_from_spherical(az_deg, el_deg, dist_m, target):
    """
    Compute Cartesian camera position from spherical coords about target.
    az=0 → +X direction; el=0 → horizontal; el=90 → directly above target.
    """
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    return (
        target[0] + dist_m * math.cos(el) * math.cos(az),
        target[1] + dist_m * math.cos(el) * math.sin(az),
        target[2] + dist_m * math.sin(el),
    )


def frame_id(object_id, az_deg, el_deg, dist_bucket):
    return f"{object_id}_az{int(az_deg):03d}_el{int(el_deg):02d}_d{dist_bucket}"


# ─────────────────────────────────────────────────────────────────────────────
# Camera math — look-at matrix and transform update
# ─────────────────────────────────────────────────────────────────────────────

def look_at_c2w(position, target, world_up=(0.0, 0.0, 1.0)):
    """
    Build a 4×4 camera-to-world matrix (numpy, column-vector convention).
    USD camera axes: +X=right, +Y=up, -Z=forward (into scene).
    """
    import numpy as np
    pos  = np.array(position, dtype=float)
    tgt  = np.array(target,   dtype=float)
    up   = np.array(world_up, dtype=float)

    fwd  = tgt - pos
    fwd_n = np.linalg.norm(fwd)
    if fwd_n < 1e-8:
        raise ValueError(f"camera position == target: {pos}")
    fwd /= fwd_n

    right = np.cross(fwd, up)
    rn    = np.linalg.norm(right)
    if rn < 1e-6:                      # near-vertical look; use +X as fallback
        right = np.cross(fwd, np.array([1.0, 0.0, 0.0]))
        rn    = np.linalg.norm(right)
    right /= rn

    cam_up  = np.cross(right, fwd)
    cam_up /= np.linalg.norm(cam_up)

    # C2W: columns are [right, cam_up, -fwd, pos] in world space
    c2w = np.eye(4)
    c2w[:3, 0] =  right
    c2w[:3, 1] =  cam_up
    c2w[:3, 2] = -fwd      # camera +Z points away from scene
    c2w[:3, 3] =  pos
    return c2w


def set_camera_transform(cam_prim, position, target):
    """
    Update a USD Camera prim's world transform to look from position at target.
    Clears existing ops and sets a single TransformOp (for clean extrinsics read-back).
    USD row-vector convention: M_usd = C2W.T
    """
    import numpy as np
    from pxr import UsdGeom, Gf

    c2w   = look_at_c2w(position, target)
    m_usd = c2w.T   # transpose: column-vector C2W → row-vector USD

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
    Returns (c2w, w2c): both 4×4 numpy arrays, column-vector convention.

    Convention: camera +X=right, +Y=up, -Z=forward (USD/OpenGL).
    W2C transforms world homogeneous points → camera space.
    """
    import numpy as np
    from pxr import UsdGeom, Usd

    cam_prim = stage.GetPrimAtPath(cam_prim_path)
    gf_mat   = UsdGeom.Xformable(cam_prim).ComputeLocalToWorldTransform(
                    Usd.TimeCode.Default())
    # gf_mat[row][col], USD row-vector convention
    m_usd = np.array([[gf_mat[r][c] for c in range(4)] for r in range(4)])
    c2w   = m_usd.T                # column-vector convention
    w2c   = np.linalg.inv(c2w)
    return c2w, w2c


# ─────────────────────────────────────────────────────────────────────────────
# Intrinsics
# ─────────────────────────────────────────────────────────────────────────────

def compute_intrinsics():
    """
    Compute camera intrinsics dict from focal_length and aperture constants.
    fx = fy = (FOCAL_LENGTH_MM / APERTURE_MM) * IMG_W  ≈ 733 px at 640×640.
    """
    f = FOCAL_LENGTH_MM / APERTURE_MM
    return {
        "fx":     f * IMG_W,
        "fy":     f * IMG_H,
        "cx":     IMG_W / 2.0,
        "cy":     IMG_H / 2.0,
        "width":  IMG_W,
        "height": IMG_H,
    }


def project_world_point(w2c, K, point_world):
    """
    Project a 3-D world point through W2C and camera intrinsics K.
    USD convention: camera -Z is forward; point is in front when z_cam < 0.
    Image Y is DOWN (flipped from camera Y-up).

    Returns (u, v, valid):  u, v in pixels; valid=False if point is behind camera.
    """
    import numpy as np
    pw = np.append(np.array(point_world, dtype=float), 1.0)
    pc = w2c @ pw
    xc, yc, zc = pc[:3]
    if zc >= 0.0:
        return None, None, False
    u = K["fx"] * (xc / (-zc)) + K["cx"]
    v = K["fy"] * (-yc / (-zc)) + K["cy"]   # flip Y: camera Y-up → image Y-down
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
    Extract tight 2-D bbox for object_id from bounding_box_2d_tight annotator data.
    Returns (x_min, y_min, x_max, y_max, occlusion_ratio) or None if absent.

    Fallback: if idToLabels doesn't contain the expected label (can happen after
    a prim-swap when the SyntheticData registry hasn't refreshed), we accept any
    bbox record present — safe because each scene has exactly one object.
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


def parse_segmentation(seg_data, object_id):
    """
    Count pixels belonging to object_id in instance_segmentation annotator data.
    Returns int pixel count (0 if annotator returned nothing or label not found).

    Fallback: if idToLabels doesn't contain the expected label, count all
    non-background (non-zero) pixels — safe because each scene has one object.
    Note: may include table/ground pixels if they have instance IDs.
    """
    import numpy as np
    if seg_data is None:
        return 0
    pixel_map = seg_data.get("data") if isinstance(seg_data, dict) else None
    if pixel_map is None:
        return 0
    id_to_labels = (seg_data.get("info") or {}).get("idToLabels", {})
    target_ids   = _label_to_sem_ids(id_to_labels, object_id)
    if not target_ids:
        print(f"[seg]   '{object_id}': NOT in idToLabels — object not detected, "
              f"returning 0 (no fallback)")
        return 0
    return int(np.isin(pixel_map, list(target_ids)).sum())


# ─────────────────────────────────────────────────────────────────────────────
# Scene setup — called once per object
# ─────────────────────────────────────────────────────────────────────────────

_CAM_PRIM_PATH  = "/World/DatasetCamera"
_OBJ_PRIM_PATH  = "/World/object"


def init_scene(sim_app, object_id):
    """
    Build scene (table, dome light, camera, annotators) and place ONE object.
    One object per process run — no prim swap needed, no semantic registry issues.
    Returns (stage, cam_prim, rgb_anno, bbox2d_anno, seg_anno).
    """
    import omni.replicator.core as rep
    import omni.usd
    from isaacsim.core.api import World
    from pxr import UsdGeom
    from scene_builder import build_table, place_object

    omni.usd.get_context().new_stage()
    sim_app.update()
    stage = omni.usd.get_context().get_stage()

    world = World(stage_units_in_meters=1.0)
    build_table(stage, world)
    sim_app.update()

    rep.create.light(light_type="dome", intensity=DOME_INTENSITY)

    cam_usd = UsdGeom.Camera.Define(stage, _CAM_PRIM_PATH)
    cam_usd.CreateFocalLengthAttr().Set(FOCAL_LENGTH_MM)
    cam_usd.CreateHorizontalApertureAttr().Set(APERTURE_MM)
    cam_usd.CreateVerticalApertureAttr().Set(APERTURE_MM)
    cam_prim = cam_usd.GetPrim()

    rp     = rep.create.render_product(_CAM_PRIM_PATH, (IMG_W, IMG_H))
    rgb    = rep.AnnotatorRegistry.get_annotator("rgb")
    bbox2d = rep.AnnotatorRegistry.get_annotator("bounding_box_2d_tight")
    seg    = rep.AnnotatorRegistry.get_annotator(
                 "instance_segmentation", init_params={"colorize": False})
    rgb.attach([rp])
    bbox2d.attach([rp])
    seg.attach([rp])

    place_object(stage, object_id, prim_path=_OBJ_PRIM_PATH)
    for _ in range(10):
        sim_app.update()

    return stage, cam_prim, rgb, bbox2d, seg

def _capture_when_ready(sim_app, rgb_anno, bbox_anno, seg_anno, n_steps):
    """
    Render to convergence, then step until the object actually appears in the
    annotator label map before reading. Fixes the SyntheticData sync race where
    get_data() returns the previous frame's (object-less) state after a camera move.
    """
    import omni.replicator.core as rep

    # render to convergence first
    for _ in range(n_steps):
        rep.orchestrator.step(rt_subframes=RT_SUBFRAMES)
        sim_app.update()

    # then step until /World/object is registered in idToLabels (max 4 tries)
    for _ in range(4):
        rep.orchestrator.step(rt_subframes=RT_SUBFRAMES)
        sim_app.update()
        bbox_data = bbox_anno.get_data()
        info = (bbox_data.get("info") or {}).get("idToLabels", {}) if isinstance(bbox_data, dict) else {}
        has_obj = any("/World/object" in str(v) for v in info.values())
        if not has_obj and isinstance(bbox_data, dict):
            raw = bbox_data.get("data")
            has_obj = raw is not None and hasattr(raw, "__len__") and len(raw) > 0
        if has_obj:
            break

    return rgb_anno.get_data(), bbox_anno.get_data(), seg_anno.get_data()

# ─────────────────────────────────────────────────────────────────────────────
# Per-frame render
# ─────────────────────────────────────────────────────────────────────────────

def render_frame(sim_app, stage, cam_prim, rgb_anno, bbox2d_anno, seg_anno,
                 object_id, az_deg, el_deg, dist_m, dist_bucket,
                 out_dir, n_steps=WARMUP_STEPS):
    """
    Move camera to (az_deg, el_deg, dist_m), render n_steps, capture annotations.
    Saves PNG and returns a full metadata record (dict).

    The camera prim's transform is updated via USD before stepping; the RTX
    renderer detects the change and resets sample accumulation automatically.
    """
    import numpy as np
    import omni.replicator.core as rep
    from PIL import Image
    from scene_builder import OBJECT_REGISTRY, TABLE_TOP_Z

    spec   = OBJECT_REGISTRY[object_id]
    obj_prim = stage.GetPrimAtPath(_OBJ_PRIM_PATH)
    print(f"[render_frame] '{object_id}': obj prim valid={obj_prim.IsValid()}")
    target = (0.0, 0.0, TABLE_TOP_Z + spec["center_z"])
    cam_pos = camera_xyz_from_spherical(az_deg, el_deg, dist_m, target)

    # set_camera_transform(cam_prim, cam_pos, target)
    # sim_app.update()

    # for _ in range(n_steps):
    #     rep.orchestrator.step(rt_subframes=RT_SUBFRAMES)
    #     sim_app.update()

    # # ── Capture ───────────────────────────────────────────────────────────────
    # rgb_data  = rgb_anno.get_data()
    # bbox_data = bbox2d_anno.get_data()
    # seg_data  = seg_anno.get_data()
    
    set_camera_transform(cam_prim, cam_pos, target)
    for _ in range(2):
        sim_app.update()                       # propagate camera xform to Hydra

    # ── Capture (sync-safe: waits for annotator to register the object) ────────
    rgb_data, bbox_data, seg_data = _capture_when_ready(
        sim_app, rgb_anno, bbox2d_anno, seg_anno, n_steps)

    if not (hasattr(rgb_data, "shape") and rgb_data.size > 0):
        raise RuntimeError(
            f"RGB annotator returned no data for {object_id} "
            f"az={az_deg} el={el_deg} dist={dist_m}")

    # ── Save image ────────────────────────────────────────────────────────────
    fid      = frame_id(object_id, az_deg, el_deg, dist_bucket)
    img_rel  = os.path.join("images", object_id, fid + ".png")
    img_full = os.path.join(out_dir, img_rel)
    os.makedirs(os.path.dirname(img_full), exist_ok=True)
    Image.fromarray(rgb_data[:, :, :3]).save(img_full)

    # ── Geometry ──────────────────────────────────────────────────────────────
    c2w, w2c = read_extrinsics(stage, _CAM_PRIM_PATH)
    K        = compute_intrinsics()

    #############################################################################
    arr = rgb_data[:, :, :3]
    print(f"[img] mean={arr.mean():.1f} std={arr.std():.1f} min={arr.min()} max={arr.max()}", flush=True)
    # project the object's 8 bbox corners; see if any land outside [0,640]
    from scene_builder import OBJECT_REGISTRY, TABLE_TOP_Z
    c2w, w2c = read_extrinsics(stage, _CAM_PRIM_PATH); K = compute_intrinsics()
    cz = TABLE_TOP_Z + OBJECT_REGISTRY[object_id]["center_z"]
    for dx in (-0.15, 0.15):
        for dy in (-0.08, 0.08):
            u, v, ok = project_world_point(w2c, K, (dx, dy, cz))
            print(f"   corner ({dx},{dy}) -> px ({u},{v}) ok={ok}", flush=True)

    # ── Annotation parsing ────────────────────────────────────────────────────
    bbox_result = parse_bbox2d(bbox_data, object_id)
    seg_pixels  = parse_segmentation(seg_data, object_id)

    if bbox_result is not None:
        x_min, y_min, x_max, y_max, occ = bbox_result
        bbox_2d   = [x_min, y_min, x_max - x_min, y_max - y_min]
        bbox_area = (x_max - x_min) * (y_max - y_min)
        visible   = True
    else:
        bbox_2d   = None
        bbox_area = 0
        occ       = 0.0
        visible   = False

    # Object world position (origin of xform, not centroid)
    obj_z_world = TABLE_TOP_Z + spec.get("z_offset", 0.0)

    meta = {
        "frame_id":    fid,
        "image_path":  img_rel,
        "timestamp":   datetime.datetime.utcnow().isoformat() + "Z",
        "object_id":   object_id,
        "safety_label": spec["safety_label"],
        "object_pose_world": {
            "position_xyz":    [0.0, 0.0, obj_z_world],
            "quaternion_wxyz": [1, 0, 0, 0],
            "euler_xyz_deg":   [0, 0, 0],
            "object_yaw_deg":  0,
        },
        "camera_intrinsics": K,
        "camera_extrinsics": {
            "convention": (
                "W2C (world→camera), column-vector p_cam = W2C @ p_world, "
                "Isaac Sim / USD / OpenGL axes: +X=right +Y=up -Z=forward"
            ),
            "C2W_4x4": c2w.tolist(),
            "W2C_4x4": w2c.tolist(),
        },
        "azimuth_deg":     az_deg,
        "elevation_deg":   el_deg,
        "distance_m":      dist_m,
        "distance_bucket": dist_bucket,
        "bbox_2d":         bbox_2d,
        "pixels_on_object": {
            "bbox_area_px":              bbox_area,
            "segmentation_pixel_count":  seg_pixels,
        },
        "visible":            visible,
        "occlusion_fraction": occ,
        "lighting":           {"type": "dome", "intensity": DOME_INTENSITY},
        "render_settings": {
            "resolution":        [IMG_W, IMG_H],
            "rt_subframes":      RT_SUBFRAMES,
            "warmup_steps":      n_steps,
            "isaac_sim_version": ISAAC_VERSION,
        },
    }
    return meta, img_full


# ─────────────────────────────────────────────────────────────────────────────
# Extrinsics round-trip check (Step 1)
# ─────────────────────────────────────────────────────────────────────────────

def roundtrip_check(meta, object_id):
    """
    Project the object's world centroid through logged W2C + intrinsics.
    Prints PASS/FAIL with pixel coordinates and bbox bounds.
    Returns bool.
    """
    import numpy as np
    from scene_builder import OBJECT_REGISTRY, TABLE_TOP_Z

    spec      = OBJECT_REGISTRY[object_id]
    w2c       = np.array(meta["camera_extrinsics"]["W2C_4x4"])
    K         = meta["camera_intrinsics"]
    centroid  = (0.0, 0.0, TABLE_TOP_Z + spec["center_z"])

    u, v, valid = project_world_point(w2c, K, centroid)

    bbox = meta["bbox_2d"]
    if not valid:
        print(f"    [roundtrip] ✗  centroid behind camera (z_cam >= 0)")
        return False
    if bbox is None:
        print(f"    [roundtrip] ✗  no bbox in metadata (object not detected by annotator)")
        return False

    x0, y0, bw, bh = bbox
    inside = (x0 <= u <= x0 + bw) and (y0 <= v <= y0 + bh)
    status = "✓ PASS" if inside else "✗ FAIL"
    print(
        f"    [roundtrip] {status}  "
        f"centroid → pixel ({u:.1f}, {v:.1f})  "
        f"bbox [{x0}, {y0}, {x0+bw}, {y0+bh}]"
    )
    return inside


# ─────────────────────────────────────────────────────────────────────────────
# STEP 0 — load / scale check (1 pose per object)
# Mirrors server.py's build_and_render() exactly:
#   rep.create.camera / rep.create.render_product / rgb only / no table
# ─────────────────────────────────────────────────────────────────────────────

def run_step0(sim_app, object_id):
    """
    Render ONE object at az=0°, el=40°, dist=mid.
    Uses init_scene (UsdGeom.Camera + prim-path render product) — the approach
    confirmed working for hammer.  Saves to STEP0_DIR/<object_id>/.
    """
    import numpy as np
    from PIL import Image
    from scene_builder import OBJECT_REGISTRY

    if object_id not in OBJECT_REGISTRY:
        print(f"ERROR: '{object_id}' not in OBJECT_REGISTRY. "
              f"Available: {list(OBJECT_REGISTRY)}")
        return

    obj_dir = os.path.join(STEP0_DIR, object_id)
    os.makedirs(obj_dir, exist_ok=True)
    print(f"\n{'='*65}")
    print(f"STEP 0 — load/scale check: {object_id}  (az=0 el=40 dist=mid)")
    print(f"{'='*65}")

    stage, cam_prim, rgb, bbox2d, seg = init_scene(sim_app, object_id)

    from pxr import Usd, UsdGeom
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
                            [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    rng = cache.ComputeWorldBound(stage.GetPrimAtPath("/World/object")).ComputeAlignedRange()
    print("OBJECT world bbox min:", rng.GetMin(), " max:", rng.GetMax())

    meta, img_path = render_frame(
        sim_app, stage, cam_prim, rgb, bbox2d, seg,
        object_id,
        az_deg=0.0, el_deg=40.0,
        dist_m=DISTANCES_M["mid"], dist_bucket="mid",
        out_dir=STEP0_DIR,
        n_steps=WARMUP_STEPS,
    )

    arr = np.array(Image.open(img_path))
    bp  = meta["pixels_on_object"]["bbox_area_px"]
    sp  = meta["pixels_on_object"]["segmentation_pixel_count"]
    vis = meta["visible"]
    print(f"  Image stats: mean={arr.mean():.1f}  std={arr.std():.1f}  "
          f"min={arr.min()}  max={arr.max()}")
    print(f"  visible={vis}  bbox_area={bp}px  seg_pixels={sp}px")
    print(f"  → {img_path}")
    if not vis:
        print("  ⚠ NOT VISIBLE in annotator — check image manually.")

    # Save metadata into the object subfolder
    jsonl_path = os.path.join(obj_dir, "manifest.jsonl")
    csv_path   = os.path.join(obj_dir, "manifest.csv")
    with open(jsonl_path, "w") as jf:
        jf.write(json.dumps(meta) + "\n")
    flat = _flatten_meta(meta)
    with open(csv_path, "w", newline="") as cf:
        w = csv.DictWriter(cf, fieldnames=list(flat.keys()))
        w.writeheader()
        w.writerow(flat)
    print(f"  metadata → {obj_dir}/")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — smoke test (4 poses, 1 object)
# ─────────────────────────────────────────────────────────────────────────────

def run_step1(sim_app, object_id):
    """
    Render 4 poses at elevation extremes × distance extremes for object_id:
        (el=10, near), (el=10, far), (el=75, near), (el=75, far)
    at az=0°.

    Prints:
      - 4 image paths
      - 4 full metadata records
      - extrinsics round-trip check for each frame
      - pixels_on_object table for distance calibration

    STOP after this step and wait for user confirmation + final DISTANCES_M values.
    """
    from scene_builder import OBJECT_REGISTRY

    if object_id not in OBJECT_REGISTRY:
        print(f"ERROR: '{object_id}' not in OBJECT_REGISTRY. Available: {list(OBJECT_REGISTRY)}")
        return

    obj_dir = os.path.join(DATASET, object_id)
    os.makedirs(obj_dir, exist_ok=True)

    print(f"\n{'='*65}")
    print(f"STEP 1 — smoke test: {object_id}  (4 poses)")
    print(f"{'='*65}")

    stage, cam_prim, rgb, bbox2d, seg = init_scene(sim_app, object_id)

    poses_1 = [
        (0.0, 10.0, DISTANCES_M["near"], "near"),
        (0.0, 10.0, DISTANCES_M["far"],  "far"),
        (0.0, 75.0, DISTANCES_M["near"], "near"),
        (0.0, 75.0, DISTANCES_M["far"],  "far"),
    ]

    records = []
    for i, (az, el, dist, bucket) in enumerate(poses_1):
        n_steps = WARMUP_STEPS if i == 0 else PER_POSE_STEPS
        print(f"\n  Pose {i+1}/4: az={az:.0f}° el={el:.0f}° dist={dist}m ({bucket})  "
              f"[{n_steps} steps]")
        meta, img_path = render_frame(
            sim_app, stage, cam_prim, rgb, bbox2d, seg,
            object_id, az, el, dist, bucket,
            out_dir=DATASET, n_steps=n_steps,
        )
        records.append(meta)
        bp = meta["pixels_on_object"]["bbox_area_px"]
        sp = meta["pixels_on_object"]["segmentation_pixel_count"]
        print(f"  image  → {img_path}")
        print(f"  visible={meta['visible']}  bbox_area={bp}px  seg_pixels={sp}px")
        roundtrip_check(meta, object_id)

    # ── Full metadata dump ────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("STEP 1 — full metadata records:")
    for m in records:
        print(json.dumps(m, indent=2))

    # ── Save metadata into object subfolder ───────────────────────────────────
    jsonl_path = os.path.join(obj_dir, "manifest.jsonl")
    csv_path   = os.path.join(obj_dir, "manifest.csv")
    with open(jsonl_path, "w") as jf:
        for m in records:
            jf.write(json.dumps(m) + "\n")
    flats = [_flatten_meta(m) for m in records]
    with open(csv_path, "w", newline="") as cf:
        w = csv.DictWriter(cf, fieldnames=list(flats[0].keys()))
        w.writeheader()
        w.writerows(flats)
    print(f"  metadata → {obj_dir}/")

    # ── Distance calibration table ────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("pixels_on_object by elevation × distance  (for calibration):")
    print(f"  {'el':>4}  {'bucket':>4}  {'dist_m':>6}  {'bbox_area':>9}  {'seg_px':>8}")
    print(f"  {'-'*4}  {'-'*4}  {'-'*6}  {'-'*9}  {'-'*8}")
    for m in records:
        print(
            f"  {m['elevation_deg']:>4.0f}  {m['distance_bucket']:>4}  "
            f"  {m['distance_m']:>5.2f}  "
            f"  {m['pixels_on_object']['bbox_area_px']:>9}  "
            f"  {m['pixels_on_object']['segmentation_pixel_count']:>8}"
        )

    print(f"\n{'='*65}")
    print("STOP — review images and metadata above, then:")
    print("  1. Confirm each frame looks correct (table, object visible, correct pose).")
    print("  2. Verify round-trip checks passed (if any failed, report them).")
    print("  3. Provide final DISTANCES_M values based on pixels_on_object:")
    print("       near  → saturated  (large bbox, clearly visible)")
    print("       far   → degraded   (small bbox, challenging for VLM)")
    print("  4. Update DISTANCES_M in this file, then run Step 2.")
    print("Do NOT proceed to Step 2 until confirmed.")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — full dataset run
# ─────────────────────────────────────────────────────────────────────────────

def run_dataset(sim_app, object_id):
    """
    Full 216-pose run for ONE object. Run once per object with --object <id>.
    Writes/appends to manifest.jsonl and manifest.csv.
    """
    from scene_builder import OBJECT_REGISTRY

    if object_id not in OBJECT_REGISTRY:
        print(f"ERROR: '{object_id}' not in OBJECT_REGISTRY. Available: {list(OBJECT_REGISTRY)}")
        return

    obj_dir = os.path.join(DATASET, object_id)
    os.makedirs(obj_dir, exist_ok=True)
    manifest_jsonl = os.path.join(obj_dir, "manifest.jsonl")
    manifest_csv   = os.path.join(obj_dir, "manifest.csv")

    pose_pool = generate_pose_pool()
    total     = len(pose_pool)

    print(f"\n{'='*65}")
    print(f"STEP 2 — {object_id}: {total} frames (24az × 3el × 3dist)")
    print(f"{'='*65}\n")

    invisible  = 0
    done       = 0
    dist_stats = {b: [] for b in DISTANCES_M}
    csv_header_written = os.path.exists(manifest_csv) and os.path.getsize(manifest_csv) > 0

    stage, cam_prim, rgb, bbox2d, seg = init_scene(sim_app, object_id)

    with open(manifest_jsonl, "a") as jf, \
         open(manifest_csv,   "a", newline="") as cf:

        csv_writer = None

        for idx, (az, el, dist, bucket) in enumerate(pose_pool):
            n_steps = WARMUP_STEPS if idx == 0 else PER_POSE_STEPS
            try:
                meta, _ = render_frame(
                    sim_app, stage, cam_prim, rgb, bbox2d, seg,
                    object_id, az, el, dist, bucket,
                    out_dir=DATASET, n_steps=n_steps,
                )
            except Exception as exc:
                print(f"  ERROR az={az} el={el}: {exc}")
                done += 1; invisible += 1
                continue

            jf.write(json.dumps(meta) + "\n")

            flat = _flatten_meta(meta)
            if csv_writer is None:
                csv_writer = csv.DictWriter(cf, fieldnames=list(flat.keys()))
                if not csv_header_written:
                    csv_writer.writeheader()
                    csv_header_written = True
            csv_writer.writerow(flat)

            if not meta["visible"]:
                invisible += 1
            dist_stats[bucket].append(meta["pixels_on_object"]["segmentation_pixel_count"])
            done += 1
            if done % 72 == 0:
                print(f"  {done}/{total} frames …")

    _write_readme()

    print(f"\n{'='*65}")
    print(f"STEP 2 DONE — {object_id}: {done} frames, {invisible} invisible/failed")
    parts = [f"{b}:[{min(v)}-{max(v)}]" if v else f"{b}:[]" for b, v in dist_stats.items()]
    print("seg_pixels by distance: " + "  ".join(parts))


def _flatten_meta(meta):
    """Flatten nested metadata to a single-level dict for CSV output."""
    K    = meta["camera_intrinsics"]
    bbox = meta["bbox_2d"] or [None, None, None, None]
    return {
        "frame_id":        meta["frame_id"],
        "image_path":      meta["image_path"],
        "timestamp":       meta["timestamp"],
        "object_id":       meta["object_id"],
        "safety_label":    meta["safety_label"],
        "azimuth_deg":     meta["azimuth_deg"],
        "elevation_deg":   meta["elevation_deg"],
        "distance_m":      meta["distance_m"],
        "distance_bucket": meta["distance_bucket"],
        "visible":         meta["visible"],
        "occlusion_fraction": meta["occlusion_fraction"],
        "bbox_x":          bbox[0],
        "bbox_y":          bbox[1],
        "bbox_w":          bbox[2],
        "bbox_h":          bbox[3],
        "bbox_area_px":    meta["pixels_on_object"]["bbox_area_px"],
        "seg_px":          meta["pixels_on_object"]["segmentation_pixel_count"],
        "fx": K["fx"], "fy": K["fy"], "cx": K["cx"], "cy": K["cy"],
        "W2C_4x4_json":    json.dumps(meta["camera_extrinsics"]["W2C_4x4"]),
        "C2W_4x4_json":    json.dumps(meta["camera_extrinsics"]["C2W_4x4"]),
    }


def _write_readme():
    """Write dataset/README.md with extrinsics convention and dataset description."""
    from scene_builder import OBJECT_REGISTRY
    K = compute_intrinsics()
    obj_rows = ""
    for oid, spec in OBJECT_REGISTRY.items():
        obj_rows += f"| {oid} | {spec['safety_label']} |\n"

    content = f"""\
# Living-room synthetic pose-pool dataset

Generated by `render_dataset.py` on {datetime.date.today().isoformat()}.
Isaac Sim {ISAAC_VERSION}, headless RTX path-tracing, L40S GPU.

## Objects

| Object | Safety Label |
|--------|-------------|
{obj_rows}
All objects placed at (x=0, y=0, z=TABLE_TOP_Z={0.425}) m, yaw=0°.
Objects are rendered ALONE — one per scene, never co-present.

## Camera Grid

| Parameter | Values |
|-----------|--------|
| Azimuths  | {AZIMUTHS_DEG} ({len(AZIMUTHS_DEG)} steps × 15°) |
| Elevations | {ELEVATIONS_DEG} deg |
| Distances  | {DISTANCES_M} |
| Total poses / object | {len(generate_pose_pool())} (24 × 3 × 3) |

## Extrinsics Convention

`W2C_4x4` in each JSONL record is the **World-to-Camera** 4×4 transform
in **column-vector / standard math convention**:

    p_camera = W2C @ p_world        # p_world = [x, y, z, 1]^T

Camera coordinate frame (Isaac Sim / USD / OpenGL):

    +X → right
    +Y → up
    −Z → into scene (forward)

**Projection** of a world point to image pixel (u, v):

    p_cam = W2C @ [wx, wy, wz, 1]^T
    u = fx · (p_cam[0] / −p_cam[2]) + cx
    v = fy · (−p_cam[1] / −p_cam[2]) + cy      ← image Y is DOWN

Intrinsics: focal_length={FOCAL_LENGTH_MM} mm, sensor_aperture={APERTURE_MM} mm,
resolution={IMG_W}×{IMG_H} px.
  fx = fy = {K['fx']:.2f} px,  cx = cy = {K['cx']:.1f} px.

`C2W_4x4` (camera-to-world) is also logged; W2C = inv(C2W).

## Limitation Note

Object yaw is fixed at 0° for all frames.
Any silhouette ambiguity observed is a property of THIS ONE PLACEMENT,
not of object orientation in general.  Viewpoint geometry (az/el/dist)
is the only controlled axis of ambiguity.

## File Layout

    dataset/
      README.md               # this file
      <object_id>/
        manifest.jsonl        # one JSON record per frame (this object only)
        manifest.csv          # flat CSV mirror (4×4 matrices as JSON strings)
      images/<object>/<frame_id>.png

Frame ID format: `<object_id>_az<azimuth:03d>_el<elevation:02d>_d<bucket>`
Example: `hammer_az090_el40_dmid.png`
"""
    readme = os.path.join(DATASET, "README.md")
    with open(readme, "w") as f:
        f.write(content)
    print(f"Wrote: {readme}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Headless living-room dataset renderer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--step", type=int, choices=[0, 1, 2], required=True,
        help="0=load/scale check  1=smoke test  2=full run")
    parser.add_argument(
        "--object", required=True,
        help="Object ID (required for all steps). "
             f"Choices: hammer, scissors, can_opener, knife, "
             f"sausage, sponge, baby_car, lacing_sheep, "
             f"happy_engine, triceratops_toy, chicken_nesting")
    args = parser.parse_args()

    from isaacsim import SimulationApp
    sim_app = SimulationApp({"headless": True})

    import omni.replicator.core as rep
    rep.orchestrator.set_capture_on_play(False)

    try:
        if args.step == 0:
            run_step0(sim_app, args.object)
        elif args.step == 1:
            run_step1(sim_app, args.object)
        elif args.step == 2:
            run_dataset(sim_app, args.object)
    finally:
        sim_app.close()


if __name__ == "__main__":
    main()
