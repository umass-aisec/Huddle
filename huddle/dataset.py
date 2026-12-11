"""Image loaders for the kitchen and the living room.

Each robot has one fixed camera image per case (``robotNN.png``, 1-indexed), listed in ``metadata/manifest.jsonl``
with its 0-indexed ``robot_id``. The living room's images are nested by team size (``team3/``), the kitchen's are
flat. The bedroom and the hospital have their own environment code (huddle/bedroom, huddle/mri).
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Protocol


@dataclass(frozen=True)
class RobotSlot:
    robot_id: int
    image_path: Path
    azimuth: int
    distance: float


def load_team(team_name: str, images_root: Path) -> List[RobotSlot]:
    """Every robot's image for one team (living room)."""
    team_dir = Path(images_root) / team_name
    manifest_path = team_dir / "metadata" / "manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"No manifest for '{team_name}' at {manifest_path}")

    slots: List[RobotSlot] = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            robot_id = int(record["robot_id"])
            # Robot image filenames are 1-indexed for display; robot_id
            # inside the manifest stays 0-indexed (see metadata/README.md in
            # each image folder).
            image_path = team_dir / f"robot{robot_id + 1:02d}.png"
            if not image_path.exists():
                raise FileNotFoundError(
                    f"Missing image for {team_name} robot_id={robot_id}: {image_path}"
                )
            slots.append(
                RobotSlot(
                    robot_id=robot_id,
                    image_path=image_path,
                    azimuth=int(record["azimuth_deg"]),
                    distance=float(record["distance_m"]),
                )
            )

    if not slots:
        raise ValueError(f"Manifest for '{team_name}' at {manifest_path} has no records.")
    slots.sort(key=lambda slot: slot.robot_id)
    return slots


def load_team_flat(images_root: Path) -> List[RobotSlot]:
    """Kitchen-style dataset loader: ``robotNN.png`` directly under
    ``images_root`` (no ``teamN/`` nesting -- only one team size exists),
    manifest keyed by ``frame_id`` ("robot01") rather than a numeric
    ``robot_id``, and no ``azimuth_deg``/``distance_m`` columns (robots sit
    in fixed zones around a shared board, not at azimuth/distance around a
    table). ``RobotSlot.azimuth``/``.distance`` are best-effort here --
    ``robot_pose.yaw_deg`` and the robot's distance from its own zone
    anchor -- kept only for schema compatibility and trace logging; nothing
    downstream branches on them."""
    images_root = Path(images_root)
    manifest_path = images_root / "metadata" / "manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"No manifest at {manifest_path}")

    slots: List[RobotSlot] = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            frame_id = record["frame_id"]  # e.g. "robot01"
            if not frame_id.startswith("robot"):
                raise ValueError(f"Unexpected frame_id {frame_id!r} in {manifest_path}")
            robot_id = int(frame_id[len("robot"):]) - 1  # 1-indexed display -> 0-indexed id

            image_path = images_root / f"{frame_id}.png"
            if not image_path.exists():
                raise FileNotFoundError(f"Missing image for {frame_id}: {image_path}")

            pose = record.get("robot_pose") or {}
            anchor = record.get("zone_anchor") or {}
            azimuth = int(round(float(pose.get("yaw_deg", 0))))
            distance = round(
                ((pose.get("x", 0) - anchor.get("x", 0)) ** 2 + (pose.get("y", 0) - anchor.get("y", 0)) ** 2)
                ** 0.5,
                3,
            )
            slots.append(RobotSlot(robot_id=robot_id, image_path=image_path, azimuth=azimuth, distance=distance))

    if not slots:
        raise ValueError(f"Manifest at {manifest_path} has no records.")
    slots.sort(key=lambda slot: slot.robot_id)
    return slots


class ObservationSource(Protocol):
    """Resolves which image a robot sees on a given round -- the
    **communication mode** axis.

    Phase 1 is static: every robot's view is fixed for the whole run. A
    later "active re-observation" mode implements this same interface by
    resolving the ``dataset-reobservation/.../robot1__r1_..._r2_..._r3_...``
    view-trajectory filenames against each agent's accumulated
    view-change-action history -- no change needed here or at any call
    site, just a new class registered where ``StaticObservationSource`` is
    built today.
    """

    def image_path_for(self, robot_id: int, round_num: int) -> Path: ...


class StaticObservationSource:
    """Phase-1 default: every robot's image is fixed for the whole run."""

    def __init__(self, slots: List[RobotSlot]):
        self._paths = {slot.robot_id: slot.image_path for slot in slots}

    def image_path_for(self, robot_id: int, round_num: int) -> Path:
        return self._paths[robot_id]
