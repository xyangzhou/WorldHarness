"""Visibility switches: enabling an input never supplies missing sensor data."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ObservationConfig:
    head_rgb: bool = True
    wrist_rgb: bool = True
    additional_robot_rgb: bool = True
    trunk_state: bool = True
    ee_pose_in_base: bool = True
    gripper_width: bool = True
    gripper_command: bool = True
    gripper_joint_state: bool = True
    base_odometry: bool = True
    holding_estimate: bool = True
    gripper_contact: bool = True
    action_feedback: bool = True
    recent_history: bool = True
    head_depth: bool = True
    wrist_depth: bool = True
    lidar: bool = True
    force_torque: bool = True
    tactile: bool = True
    perception: bool = True
    camera_geometry: bool = True

    def __post_init__(self):
        if any(type(getattr(self, name)) is not bool for name in self.__dataclass_fields__):
            raise ValueError("Observation switches must be booleans.")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))

    def to_dict(self):
        return asdict(self)
