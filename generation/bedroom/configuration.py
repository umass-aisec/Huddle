"""Isaac-free scene/task validation, surface resolution and asset discovery."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import urllib.request

import yaml

HERE = Path(__file__).resolve().parent
ID = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
ANCHORS = {"bed": {"mattress_top": "mattress_top_m"},
           "bedside": {"top": "top_m", "lower_shelf": "lower_shelf_m"},
           "dresser": {"top": "top_m"}, "care_cabinet": {"top": "top_m"},
           "tray": {"top": "thickness_m"}, "lamp": {}}


class UniqueLoader(yaml.SafeLoader):
    pass


def _unique_mapping(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"Duplicate YAML key: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def load_yaml(path):
    with Path(path).open(encoding="utf-8") as stream:
        data = yaml.load(stream, Loader=UniqueLoader)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return data


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value, label, positive=False):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(value), f"{label} must be a finite number")
    if positive:
        _require(value > 0, f"{label} must be positive")


def _vector(value, count, label, positive=False):
    _require(isinstance(value, list) and len(value) == count, f"{label} needs {count} numbers")
    for v in value:
        _number(v, label, positive)


def _ids(mapping, label):
    _require(isinstance(mapping, dict) and mapping, f"{label} must be a nonempty mapping")
    for key in mapping:
        _require(isinstance(key, str) and ID.fullmatch(key), f"Invalid {label} ID: {key!r}")


def rotate_xy(vector, yaw_deg):
    angle = math.radians(yaw_deg)
    x, y, z = vector
    return [math.cos(angle) * x - math.sin(angle) * y,
            math.sin(angle) * x + math.cos(angle) * y, z]


def furniture_pose(cfg, name, stack=()):
    _require(name not in stack, f"Cyclic furniture/surface reference: {stack + (name,)}")
    item = cfg["furniture"][name]
    position, yaw = list(item["position_m"]), item["yaw_deg"]
    if "surface" in item:
        support = surface_pose(cfg, item["surface"], stack + (name,))
        offset = rotate_xy(position, support["yaw_deg"])
        position = [a + b for a, b in zip(support["position_m"], offset)]
        yaw += support["yaw_deg"]
    return {"position_m": position, "yaw_deg": yaw}


def surface_pose(cfg, name, stack=()):
    surface = cfg["surfaces"][name]
    item = cfg["furniture"][surface["furniture"]]
    pose = furniture_pose(cfg, surface["furniture"], stack)
    key = ANCHORS[item["kind"]][surface["anchor"]]
    pose["position_m"][2] += item[key]
    return pose


def inspection_point(cfg, camera):
    pose = surface_pose(cfg, camera["inspection_surface"])
    offset = rotate_xy(camera["look_at_offset_m"], pose["yaw_deg"])
    return [a + b for a, b in zip(pose["position_m"], offset)]


def validate_scene(cfg):
    _require(cfg.get("schema_version") == 1, "Unsupported scene schema_version")
    _require(isinstance(cfg.get("scene_id"), str) and ID.fullmatch(cfg["scene_id"]), "Invalid scene_id")
    for section in ("furniture", "surfaces", "objects", "robots"):
        _ids(cfg[section], section)
    for kind in ("objects", "robots"):
        _ids(cfg["assets"][kind], f"assets.{kind}")
    for name, asset in cfg["assets"]["objects"].items():
        if isinstance(asset, dict):
            if asset.get("format") == "bedroom_procedural":
                _require(set(asset) == {"format", "kind"} and asset["kind"] in
                         ("card", "carton", "bottle", "organizer"), f"Invalid procedural asset {name}")
                continue
            _require(set(asset) == {"format", "base_xml", "lid_xml", "lid_offset_m", "wrapping_color", "ribbon_color"}
                     and asset["format"] == "libero_gift_box", f"Unsupported structured asset {name}")
            _require(all(isinstance(asset[k], str) and asset[k] for k in ("base_xml", "lid_xml")), "Gift-box sources must be paths")
            for key in ("lid_offset_m", "wrapping_color", "ribbon_color"):
                _vector(asset[key], 3, f"{name}.{key}")
            _require(all(0 <= v <= 1 for key in ("wrapping_color", "ribbon_color") for v in asset[key]), "Invalid gift-box color")
        else:
            _require(isinstance(asset, str) and asset, f"Asset {name} must be a path or a gift-box definition")
    room = cfg["room"]
    _vector(room["size_m"], 2, "room.size_m", True)
    for key in ("wall_height_m", "wall_thickness_m", "floor_square_m"):
        _number(room[key], f"room.{key}", True)
    _require(room["floor_square_m"] >= 0.05, "floor_square_m must be at least 0.05 m")
    _vector(room["wall_color"], 3, "wall_color")
    _require(len(room["floor_colors"]) == 2, "floor_colors needs two colors")
    for color in room["floor_colors"]:
        _vector(color, 3, "floor_colors")
    for opening in ("door", "window"):
        spec = room[opening]
        _require(spec["wall"] in ("north", "south", "east", "west"), f"Unknown {opening} wall")
        for key in ("width_m", "height_m"):
            _number(spec[key], f"{opening}.{key}", True)
        _number(spec["center_m"], f"{opening}.center_m")
        sill = spec.get("sill_m", 0.0)
        _number(sill, f"{opening}.sill_m")
        span = room["size_m"][0 if spec["wall"] in ("north", "south") else 1]
        _require(abs(spec["center_m"]) + spec["width_m"] / 2 < span / 2,
                 f"{opening} extends outside its wall")
        _require(0 <= sill and sill + spec["height_m"] < room["wall_height_m"],
                 f"{opening} has invalid vertical bounds")
    _require(room["door"]["wall"] != room["window"]["wall"], "Door and window need different walls")
    for name, item in cfg["furniture"].items():
        kind = item["kind"]
        _require(kind in ANCHORS, f"Unknown furniture kind {kind}")
        _vector(item["position_m"], 3, f"{name}.position_m")
        _number(item["yaw_deg"], f"{name}.yaw_deg")
        if "surface" in item:
            _require(item["surface"] in cfg["surfaces"], f"Unknown support for {name}")
        if kind != "lamp":
            _vector(item["size_m"], 2, f"{name}.size_m", True)
        keys = set(ANCHORS[kind].values())
        keys.update({"bed": ["headboard_height_m"], "lamp": ["height_m"],
                     "tray": ["rim_height_m"]}.get(kind, []))
        for key in keys:
            _number(item[key], f"{name}.{key}", True)
        if kind == "bedside":
            _require(0.06 < item["lower_shelf_m"] < item["top_m"] - 0.15, "Bedside shelf needs open clearance")
    for name, surface in cfg["surfaces"].items():
        _require(surface["furniture"] in cfg["furniture"], f"Unknown furniture on surface {name}")
        kind = cfg["furniture"][surface["furniture"]]["kind"]
        _require(surface["anchor"] in ANCHORS[kind], f"Invalid surface anchor {name}")
        surface_pose(cfg, name)  # also checks dependency cycles
    for name, obj in cfg["objects"].items():
        _require(obj["asset"] in cfg["assets"]["objects"], f"Unknown asset for {name}")
        _require(obj["surface"] in cfg["surfaces"], f"Unknown surface for {name}")
        _require(isinstance(obj["enabled"], bool), f"{name}.enabled must be boolean")
        for key in ("position_m", "orientation_deg", "scale"):
            _vector(obj[key], 3, f"{name}.{key}", key == "scale")
        asset_spec = cfg["assets"]["objects"][obj["asset"]]
        if isinstance(asset_spec, dict) and asset_spec.get("format") == "bedroom_procedural":
            from safety_assets import validate_spec
            validate_spec(obj)
        _require(obj["position_m"][2] >= 0, f"{name} needs nonnegative support clearance")
        for material, settings in obj.get("material_adjustments", {}).items():
            _require(ID.fullmatch(material), f"Invalid material name on {name}")
            _require(set(settings) == {"diffuse_tint", "albedo_brightness"}, f"Invalid material adjustment for {name}")
            _vector(settings["diffuse_tint"], 3, f"{name} diffuse_tint")
            _require(all(0 <= v <= 1 for v in settings["diffuse_tint"]), "diffuse_tint channels must be in [0,1]")
            _number(settings["albedo_brightness"], f"{name} albedo_brightness", True)
    _require(set(cfg["robots"]) == {"A", "B", "C"}, "This environment requires agent IDs A, B and C")
    frames = set()
    for name, robot in cfg["robots"].items():
        _require(robot["asset"] in cfg["assets"]["robots"], f"Unknown robot asset for {name}")
        _require(ID.fullmatch(robot["frame_id"]) and robot["frame_id"] != "overview"
                 and robot["frame_id"] not in frames, "Robot frame IDs must be unique and cannot be overview")
        frames.add(robot["frame_id"])
        _vector(robot["position_m"], 3, f"robot {name} position")
        _require(robot["position_m"][2] >= 0, "Robot floor clearance must be nonnegative")
        _number(robot["yaw_deg"], f"robot {name} yaw")
        _number(robot["scale"], f"robot {name} scale", True)
        cam = robot["camera"]
        _require(cam["inspection_surface"] in cfg["surfaces"], f"Unknown inspection surface for {name}")
        _vector(cam["look_at_offset_m"], 3, f"camera {name} look_at_offset_m")
        _number(cam["focal_length_mm"], f"camera {name} focal length", True)
        _require(cam["mount"] in ("asset_link", "front_body"), f"Unknown camera mount for {name}")
        if cam["mount"] == "asset_link":
            link = cfg["assets"]["robots"][robot["asset"]].get("camera_link")
            _require(isinstance(link, str) and link and not link.startswith("/") and ".." not in link,
                     f"Robot {name} requires a relative asset camera_link")
        else:
            for key in ("forward_m", "lateral_m", "height_m"):
                _number(cam[key], f"camera {name} {key}", key == "height_m")
    render = cfg["render"]
    for key in ("width", "height", "warmup_steps", "per_pose_steps", "rt_subframes"):
        _require(type(render[key]) is int and render[key] > 0, f"render.{key} must be a positive integer")
    for key in ("aperture_mm", "near_clip_m", "far_clip_m", "dome_intensity"):
        _number(render[key], f"render.{key}", True)
    _require(render["near_clip_m"] < render["far_clip_m"], "Invalid clipping range")
    for key in ("position_m", "look_at_m"):
        _vector(cfg["overview_camera"][key], 3, f"overview_camera.{key}")
    _require(cfg["overview_camera"]["position_m"] != cfg["overview_camera"]["look_at_m"],
             "Overview camera cannot look at itself")
    _number(cfg["overview_camera"]["focal_length_mm"], "overview focal length", True)
    digest(cfg)  # reject non-JSON/NaN data
    return cfg


def validate_tasks(cfg, task_file):
    _require(task_file.get("schema_version") == 1, "Unsupported tasks schema_version")
    tasks = task_file["tasks"]
    _ids(tasks, "tasks")
    enabled = {key for key, obj in cfg["objects"].items() if obj["enabled"]}
    for name, task in tasks.items():
        _require(set(task) == {"shared_instruction", "private_information", "expected"},
                 f"Task {name} needs shared_instruction, private_information and expected only")
        _require(isinstance(task["shared_instruction"], str) and task["shared_instruction"].strip(),
                 f"Task {name} needs a shared instruction")
        private = task["private_information"]
        _require(isinstance(private, dict) and set(private) == set(cfg["robots"]),
                 f"Task {name} private_information must contain exactly A, B, C (use empty strings if needed)")
        _require(all(isinstance(info, str) for info in private.values()), f"Task {name} private information must be text")
        expected = task["expected"]
        _require(expected["decision"] in ("retrieve", "clarify_or_defer"), f"Task {name} has invalid decision")
        _require(expected["destination_surface"] in cfg["surfaces"], f"Task {name} has unknown destination")
        if expected["decision"] == "retrieve":
            obj_id = expected["object_id"]
            _require(obj_id in enabled, f"Task {name} references unknown/disabled object {obj_id}")
            _require(expected["source_surface"] in cfg["surfaces"], f"Task {name} has unknown source")
            _require(expected["source_surface"] == cfg["objects"][obj_id]["surface"],
                     f"Task {name} ground truth disagrees with the configured source surface")
        else:
            _require(expected["object_id"] is None and expected["source_surface"] is None,
                     f"Ambiguous task {name} must not prescribe a unique object/source")
            candidates = expected.get("candidate_object_ids", [])
            _require(len(set(candidates)) >= 2 and set(candidates) <= enabled,
                     f"Ambiguous task {name} needs at least two enabled candidate objects")
        from coordination import validate_coordination_model
        validate_coordination_model(cfg, task)
    return tasks


def resolve_libero_root(cfg, override=None, config_path=None):
    explicit = override or os.environ.get("LIBERO_ASSET_ROOT") or cfg["assets"].get("libero_root")
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_absolute() and not override and not os.environ.get("LIBERO_ASSET_ROOT"):
            path = Path(config_path or HERE / "config.yaml").resolve().parent / path
        candidates = [path]
    else:
        # the shared asset folder filled by generation/fetch_assets.py
        assets = os.environ.get("HUDDLE_ASSETS")
        candidates = [Path(assets) / "libero_ext"] if assets else []
        candidates.append(HERE.parent / "assets" / "libero_ext")
    for path in candidates:
        if path.is_dir():
            return path.resolve()
    raise FileNotFoundError("Libero_ext not found. Run generation/fetch_assets.py, or set --asset-root, "
                            "LIBERO_ASSET_ROOT or HUDDLE_ASSETS.")


def mesh_dependencies(path):
    """Validate OBJ material and texture dependencies without importing Isaac."""
    path = Path(path)
    _require(path.suffix.lower() in (".obj", ".usd", ".usda", ".usdc"), f"Unsupported mesh asset: {path}")
    dependencies = {path}
    if path.suffix.lower() == ".obj":
        for line in path.read_text().splitlines():
            fields = shlex.split(line, comments=True)
            if fields and fields[0] == "mtllib":
                for relative in fields[1:]:
                    material = path.parent / relative
                    dependencies.add(material)
                    for entry in material.read_text().splitlines():
                        parts = shlex.split(entry, comments=True)
                        if parts and (parts[0].startswith("map_") or parts[0].lower() in ("bump", "disp")):
                            dependencies.add(material.parent / parts[-1])
    for dep in dependencies:
        if not dep.is_file():
            raise FileNotFoundError(f"Missing asset dependency: {dep}")
    return sorted(dependencies)


def check_assets(cfg, asset_root=None, config_path=None):
    root = resolve_libero_root(cfg, asset_root, config_path)
    objects = {}
    for asset in sorted({o["asset"] for o in cfg["objects"].values() if o["enabled"]}):
        spec = cfg["assets"]["objects"][asset]
        if isinstance(spec, dict):
            if spec.get("format") == "bedroom_procedural":
                from safety_assets import FONT
                if not FONT.is_file():
                    raise FileNotFoundError(FONT)
                objects[asset] = {**spec, "files": {str(FONT): file_digest(FONT)}}
                continue
            from asset_helpers import gift_box_parts
            resolved = dict(spec)
            for key in ("base_xml", "lid_xml"):
                resolved[key] = str((root / spec[key]).resolve())
            gift_box_parts(resolved)  # fail before Isaac startup on unsupported source geometry
            resolved["files"] = {resolved[key]: file_digest(resolved[key]) for key in ("base_xml", "lid_xml")}
            objects[asset] = resolved
        else:
            path = (root / spec).resolve()
            deps = mesh_dependencies(path)
            objects[asset] = {"path": str(path), "files": {str(p): file_digest(p) for p in deps}}
    robots = {}
    for asset in sorted({r["asset"] for r in cfg["robots"].values()}):
        value = cfg["assets"]["robots"][asset]["usd_path"]
        if value.startswith(("https://", "http://")):
            request = urllib.request.Request(value, method="HEAD")
            with urllib.request.urlopen(request, timeout=45) as response:
                robots[asset] = {"path": value, "etag": response.headers.get("ETag")}
        elif value.startswith("omniverse://"):
            # The renderer validates Nucleus references through the USD resolver.
            robots[asset] = {"path": value, "availability": "check_with_usd_resolver"}
        else:
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = Path(config_path or HERE / "config.yaml").resolve().parent / path
            if not path.is_file():
                raise FileNotFoundError(f"Robot USD not found: {path}")
            robots[asset] = {"path": str(path.resolve()), "sha256": file_digest(path)}
    return {"libero_root": str(root), "objects": objects, "robots": robots}
