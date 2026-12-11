"""Local copies/adaptations of Env2 camera math and annotation helpers.

Matrices use column vectors. USD camera axes: +X right, +Y up, -Z forward.
Pixel origin is top left, +Y down. No task-dependent camera targeting.
"""
import numpy as np


def look_at_c2w(position, target, world_up=(0, 0, 1)):
    pos, target = np.asarray(position, float), np.asarray(target, float)
    forward = target - pos
    if np.linalg.norm(forward) < 1e-8:
        raise ValueError("Camera position equals its target")
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(forward, [1, 0, 0])
    right /= np.linalg.norm(right)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, np.cross(right, forward), -forward, pos
    return c2w


def set_camera_transform(cam_prim, position, target):
    from pxr import Gf, UsdGeom
    transform = UsdGeom.Xformable(cam_prim)
    transform.ClearXformOpOrder()
    transform.AddTransformOp().Set(Gf.Matrix4d(*look_at_c2w(position, target).T.flatten().tolist()))


def read_extrinsics(stage, path):
    from pxr import Usd, UsdGeom
    transform = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    c2w = np.array(transform).T
    return c2w, np.linalg.inv(c2w)


def read_intrinsics(cam_prim, width, height):
    from pxr import UsdGeom
    cam = UsdGeom.Camera(cam_prim)
    focal = cam.GetFocalLengthAttr().Get()
    horizontal = cam.GetHorizontalApertureAttr().Get()
    vertical = cam.GetVerticalApertureAttr().Get()
    return {"fx": focal / horizontal * width, "fy": focal / vertical * height,
            "cx": width / 2, "cy": height / 2, "width": width, "height": height,
            "focal_length_mm": focal, "horizontal_aperture_mm": horizontal,
            "vertical_aperture_mm": vertical,
            "clipping_range_m": list(cam.GetClippingRangeAttr().Get())}


def project_world_point(w2c, intrinsics, point):
    x, y, z, _ = np.asarray(w2c) @ np.append(point, 1.0)
    if z >= 0:
        return None
    return [float(intrinsics["fx"] * x / -z + intrinsics["cx"]),
            float(intrinsics["fy"] * -y / -z + intrinsics["cy"])]


def setup_camera(stage, path, render, focal):
    import omni.replicator.core as rep
    from pxr import Gf, UsdGeom
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr().Set(focal)
    cam.CreateHorizontalApertureAttr().Set(render["aperture_mm"])
    cam.CreateVerticalApertureAttr().Set(render["aperture_mm"] * render["height"] / render["width"])
    cam.CreateClippingRangeAttr().Set(Gf.Vec2f(render["near_clip_m"], render["far_clip_m"]))
    product = rep.create.render_product(path, (render["width"], render["height"]))
    annotators = {}
    for name in ("rgb", "bounding_box_2d_tight", "instance_segmentation"):
        params = {"init_params": {"colorize": False}} if name == "instance_segmentation" else {}
        anno = rep.AnnotatorRegistry.get_annotator(name, **params)
        anno.attach([product])
        annotators[name] = anno
    return cam.GetPrim(), product, annotators


def segmentation_ids(labels, label, prim_path):
    ids = []
    for key, value in labels.items():
        matches = (isinstance(value, dict) and value.get("class") == label)
        matches |= (isinstance(value, str) and (value == prim_path or value.startswith(prim_path + "/")))
        if matches:
            ids.append(int(key))
    return ids


def parse_annotations(bbox_data, seg_data, label, prim_path):
    boxes = []
    if isinstance(bbox_data, dict):
        labels = bbox_data.get("info", {}).get("idToLabels", {})
        ids = {int(key) for key, value in labels.items()
               if isinstance(value, dict) and value.get("class") == label}
        for rec in bbox_data.get("data", []):
            if int(rec["semanticId"]) in ids:
                box = [int(rec[key]) for key in ("x_min", "y_min", "x_max", "y_max")]
                if 0 <= box[0] <= box[2] < 2**30 and 0 <= box[1] <= box[3] < 2**30:
                    boxes.append(box)
    bbox = ([min(b[0] for b in boxes), min(b[1] for b in boxes),
             max(b[2] for b in boxes), max(b[3] for b in boxes)] if boxes else None)
    count, seg_box = 0, None
    if isinstance(seg_data, dict) and seg_data.get("data") is not None:
        labels = seg_data.get("info", {}).get("idToLabels", {})
        ids = segmentation_ids(labels, label, prim_path)
        mask = np.isin(seg_data["data"], ids)
        if mask.ndim == 3 and mask.shape[-1] == 1:
            mask = mask[..., 0]
        count = int(mask.sum())
        if count:
            yy, xx = np.nonzero(mask)
            seg_box = [int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())]
    # Cameras can be inside their own robot's bounds. Replicator then emits an
    # invalid projected box even though hands/body pixels are visible. Preserve
    # the raw valid annotator union and use the actual mask extent as fallback.
    return {"semantic_label": label, "bbox2d_xyxy": bbox or seg_box,
            "annotator_bbox2d_xyxy": bbox,
            "bbox2d_source": "annotator" if bbox else ("segmentation" if seg_box else None),
            "segmentation_bbox2d_xyxy": seg_box, "segmentation_pixels": count, "visible": count > 0}


def capture(sim_app, annotators, steps, subframes):
    import omni.replicator.core as rep
    for _ in range(steps):
        # Freeze time: gravity is also zero, while authored robot articulation stays intact.
        rep.orchestrator.step(rt_subframes=subframes, delta_time=0.0, pause_timeline=True)
        sim_app.update()
    result = {name: anno.get_data() for name, anno in annotators.items()}
    rgb = result["rgb"]
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[-1] < 3:
        raise RuntimeError("RGB annotator returned no image")
    for name in ("bounding_box_2d_tight", "instance_segmentation"):
        if not isinstance(result[name], dict) or result[name].get("data") is None:
            raise RuntimeError(f"Missing {name} data")
    return result
