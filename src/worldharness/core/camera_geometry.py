"""Robot-only camera calibration and encoder forward kinematics; no object queries."""
from __future__ import annotations

from dataclasses import dataclass
import xml.etree.ElementTree as ET

import numpy as np


def pose_matrix(position, quaternion):
    p, q = np.asarray(position, float), np.asarray(quaternion, float)
    if p.shape != (3,) or q.shape != (4,) or not np.isfinite(np.r_[p, q]).all() or np.linalg.norm(q) == 0:
        raise ValueError("A finite position and nonzero xyzw quaternion are required.")
    x, y, z, w = q / np.linalg.norm(q)
    result = np.eye(4)
    result[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    result[:3, 3] = p
    return result


def axis_rotation(axis, angle):
    axis = np.array(axis, dtype=float, copy=True)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle)*skew + (1-np.cos(angle))*(skew @ skew)


class RobotKinematics:
    def __init__(self, urdf, root="base_link"):
        self.root, self.children, self.parents = root, {}, {}
        for joint in ET.parse(urdf).getroot().findall("joint"):
            origin = joint.find("origin")
            position = np.fromstring(origin.get("xyz", "0 0 0") if origin is not None else "0 0 0", sep=" ")
            rpy = np.fromstring(origin.get("rpy", "0 0 0") if origin is not None else "0 0 0", sep=" ")
            transform = np.eye(4)
            transform[:3, 3] = position
            transform[:3, :3] = (axis_rotation([0, 0, 1], rpy[2]) @ axis_rotation([0, 1, 0], rpy[1])
                                  @ axis_rotation([1, 0, 0], rpy[0]))
            axis = joint.find("axis")
            info = (joint.get("name"), joint.get("type"), joint.find("child").get("link"), transform,
                    np.fromstring(axis.get("xyz", "1 0 0") if axis is not None else "1 0 0", sep=" "), np.eye(4))
            self.children.setdefault(joint.find("parent").get("link"), []).append(info)
            self.parents[info[2]] = joint.find("parent").get("link")

    def calibrate_joint(self, name, *, parent, child, parent_joint, child_joint, axis):
        """Replace nominal mounts with calibrated, robot-only mechanical frames."""
        if self.parents.get(child) != parent:
            raise ValueError("Calibrated joint topology must match the URDF chain.")
        joints = self.children[parent]
        for index, (joint_name, kind, link, _, _, _) in enumerate(joints):
            if joint_name == name and link == child:
                origin, post = np.asarray(parent_joint, float), np.linalg.inv(np.asarray(child_joint, float))
                direction = np.asarray(axis, float)
                if (origin.shape != (4, 4) or post.shape != (4, 4) or direction.shape != (3,)
                        or not np.isfinite(np.r_[origin.ravel(), post.ravel(), direction]).all()
                        or not np.isclose(np.linalg.norm(direction), 1)):
                    raise ValueError("Invalid calibrated joint frames or axis.")
                joints[index] = (name, kind, child, origin, direction, post)
                return
        raise ValueError("Calibrated joint is absent from the URDF chain.")

    def frames(self, positions, *, links=None):
        required = None
        if links is not None:
            required = {self.root}
            for link in links:
                seen = set()
                while link != self.root:
                    if link not in self.parents or link in seen:
                        raise ValueError(f"No URDF chain from {self.root} to {link}.")
                    seen.add(link)
                    required.add(link)
                    link = self.parents[link]
        result = {self.root: np.eye(4)}
        pending = [self.root]
        while pending:
            parent = pending.pop()
            for name, kind, child, origin, axis, post in self.children.get(parent, []):
                if required is not None and child not in required:
                    continue
                motion = np.eye(4)
                if kind in ("revolute", "continuous", "prismatic"):
                    if name not in positions or not np.isfinite(positions[name]):
                        raise ValueError(f"Missing measured encoder for {name}.")
                    if kind == "prismatic":
                        motion[:3, 3] = axis * positions[name]
                    else:
                        motion[:3, :3] = axis_rotation(axis, positions[name])
                elif kind != "fixed":
                    raise ValueError("Unsupported robot joint type in camera kinematics.")
                result[child] = result[parent] @ origin @ motion @ post
                pending.append(child)
        return result


@dataclass(frozen=True)
class CameraGeometry:
    name: str
    image_size: tuple[int, int]
    intrinsics: tuple
    camera_to_base: tuple
    control_point_base_m: tuple | None = None
    grasp_center_base_m: tuple | None = None
    grasp_reference: str = "mean_of_robot_finger_grasp_points"
    frame: str = "robot_base"
    source: str = "camera_mount_calibration_and_joint_encoder_forward_kinematics"
    depth_semantics: str = "optical_axis_z_m"
    optical_axes: str = "+X=right,+Y=down,+Z=forward"

    def __post_init__(self):
        from worldharness.core.robot_cameras import ROBOT_CAMERA_LABELS
        if (self.name not in ROBOT_CAMERA_LABELS or self.frame != "robot_base"
                or self.source != "camera_mount_calibration_and_joint_encoder_forward_kinematics"
                or self.depth_semantics != "optical_axis_z_m" or self.optical_axes != "+X=right,+Y=down,+Z=forward"
                or self.grasp_reference not in ("mean_of_robot_finger_grasp_points", "unavailable")):
            raise ValueError("Unreviewed camera geometry source/frame/reference.")
        size = tuple(self.image_size)
        if len(size) != 2 or any(type(x) is not int or x <= 0 for x in size):
            raise ValueError("Camera image size must be positive width/height.")
        object.__setattr__(self, "image_size", size)
        for name, shape in (("intrinsics", (3, 3)), ("camera_to_base", (4, 4))):
            values = np.asarray(getattr(self, name), float)
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError("Camera calibration matrices must be finite and correctly shaped.")
            object.__setattr__(self, name, tuple(tuple(float(x) for x in row) for row in values))
        k, transform = np.asarray(self.intrinsics), np.asarray(self.camera_to_base)
        if (k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1])
                or not np.allclose(transform[3], [0, 0, 0, 1])
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-5)):
            raise ValueError("Invalid camera intrinsics or rigid transform. "
                f"camera={self.name} intrinsics={k.tolist()} "
                f"rotation_gram={(transform[:3, :3].T @ transform[:3, :3]).tolist()} "
                f"rotation_determinant={np.linalg.det(transform[:3, :3])} "
                f"homogeneous_row={transform[3].tolist()}")
        for name in ("control_point_base_m", "grasp_center_base_m"):
            value = getattr(self, name)
            if value is not None:
                values = np.asarray(value, float)
                if values.shape != (3,) or not np.isfinite(values).all():
                    raise ValueError("Robot reference points must be finite xyz values.")
                object.__setattr__(self, name, tuple(float(x) for x in values))

    def project(self, point):
        if point is None:
            return None
        camera = np.linalg.solve(np.asarray(self.camera_to_base), np.r_[point, 1])[:3]
        if camera[2] <= 0:
            return None
        pixel = np.asarray(self.intrinsics) @ camera
        uv = pixel[:2] / pixel[2]
        width, height = self.image_size
        return {"pixel_uv": [round(float(x), 4) for x in uv], "optical_depth_m": round(float(camera[2]), 6),
                "inside_image": bool(0 <= uv[0] < width and 0 <= uv[1] < height)}

    def unproject(self, pixel_uv, depth_m):
        if not np.isfinite(depth_m) or depth_m <= 0:
            raise ValueError("Unprojection requires a positive metric optical-axis depth.")
        camera = np.linalg.solve(np.asarray(self.intrinsics), np.r_[pixel_uv, 1]) * depth_m
        return (np.asarray(self.camera_to_base) @ np.r_[camera, 1])[:3]

    def to_dict(self):
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    def mounting_measurements(self, control_pose=None):
        """Readable camera coordinates derived only from calibrated robot frames."""
        transform = np.asarray(self.camera_to_base)
        result = {"frame": "robot_base", "position_unit": "metres",
                  "camera_origin_base_m": transform[:3, 3].tolist(),
                  "optical_forward_axis_base": transform[:3, 2].tolist(),
                  "camera_offset_from_grasp_reference_base_m":
                      (transform[:3, 3]-self.grasp_center_base_m).tolist()
                      if self.grasp_center_base_m is not None else None}
        if control_pose is not None:
            relative = np.linalg.solve(pose_matrix(*control_pose), transform)
            result.update(camera_to_end_effector=relative.tolist(),
                          camera_offset_from_end_effector_m=relative[:3, 3].tolist())
        return result

    @classmethod
    def from_payload(cls, payload):
        if set(payload) != set(cls.__dataclass_fields__):
            raise ValueError("Unexpected camera geometry fields.")
        return cls(**payload)

    def references(self):
        point = self.grasp_center_base_m
        return {"control_point": self.project(self.control_point_base_m), "grasp_center": self.project(point),
                "base_axis_plus_1cm": {axis: self.project(np.asarray(point) + np.eye(3)[i]*0.01)
                                      for i, axis in enumerate(("+X_forward", "+Y_left", "+Z_up"))} if point else {}}
