"""Construct an R1 controller. Run worldharness scene with an ESI source JSON."""
from dataclasses import replace
import json
from worldharness.resources import CONFIG_ROOT
from worldharness.sim.esi_omnigibson import ESISession
from worldharness.sim.esi_robot_cameras import configure_robot_cameras
from worldharness.sim.esi_dual_arm import R1DualManipulationController
from worldharness.sim.esi_actions import create_r1_executor
from worldharness.sim.esi_base import BaseControlConfig
from worldharness.sim.esi_arm import ArmControlConfig
from worldharness.sim.esi_rotation import RotationControlConfig
from worldharness.sim.esi_trunk import R1TrunkController, TrunkControlConfig
from worldharness.sim.esi_gripper import GripperControlConfig
from worldharness.core.observation_config import ObservationConfig
from worldharness.core.action_compiler import MacroLimits
from worldharness.core.performance import PerformanceCounters, instrument_native_session


def create_controller(session):
    cfg = CONFIG_ROOT
    profile = json.loads((cfg / "esi_primitives_fine.json").read_text())
    gripper = GripperControlConfig.load(cfg / "esi_gripper.json")
    configure_robot_cameras(
        session, cfg / "esi_robot_cameras.json", resolution=None
    )
    controller = R1DualManipulationController(
        session,
        replace(BaseControlConfig.load(cfg / "esi_base.json"), **profile["base"]),
        arm_config=replace(
            ArmControlConfig.load(cfg / "esi_arm.json"), **profile["arm"]
        ),
        gripper_config=gripper,
        rotation_config=replace(
            RotationControlConfig.load(cfg / "esi_rotation.json"),
            **profile["rotation"],
        ),
    )
    controller.trunk_controller = R1TrunkController(
        controller,
        replace(
            TrunkControlConfig.load(cfg / "esi_trunk.json"), **profile["trunk"]
        ),
    )
    executor = create_r1_executor(controller)
    executor.macro_execution = "primitive_replay"
    executor.macro_limits = MacroLimits(
        **json.loads((cfg / "esi_parameterized_fine.json").read_text())
    )
    return controller, executor


def control_metadata(controller, executor, question):
    """Publish the motion units and bounds used by this controller."""
    from .sim.esi_base import BASE_FRAME
    from .sim.esi_rotation import ROTATION_FRAME

    return dict(
        question=question, robot_type=type(controller.session.robot).__name__,
        robot_name=controller.session.robot.name, grasp_mode=controller.session.robot.grasping_mode,
        camera_selected=controller.session.camera_name, wrist_camera_selected=controller.session.wrist_camera_name,
        capabilities=executor.capabilities.to_dict(),
        base_control=dict(config=vars(controller.config), frame=BASE_FRAME),
        arm_control=dict(config=vars(controller.arm_config), working_arm=controller.working_arm),
        gripper_control=dict(config=vars(controller.gripper_config), working_arm=controller.working_arm),
        rotation_control=dict(config=vars(controller.rotation_config), frame=ROTATION_FRAME),
        trunk_control=dict(config=vars(controller.trunk_controller.config)),
        parameterized_actions=dict(resolution=executor.primitive_resolution.to_dict(),
                                   limits=executor.macro_limits.to_dict()),
        performance={"human_preview": False},
    )


def serve_scene(source, instruction, gpu, port, seed, recording_mode=None, recording_dir="recordings"):
    """Open an R1 HTTP endpoint on an ESI scene supplied by the caller."""
    import os
    import random
    import subprocess
    import tempfile
    import numpy as np
    import torch
    from .sim.device import install_gpu_selection, isolate_texture_cache
    from .sim.esi_web import run_esi_control

    uuid = subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid",
                                    "--format=csv,noheader"], text=True).strip()
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID", OMNIGIBSON_GPU_ID="0")
    os.environ.setdefault("OMNIGIBSON_HEADLESS", "1")
    if not os.environ.get("OMNIGIBSON_APPDATA_PATH"):
        os.environ["OMNIGIBSON_APPDATA_PATH"] = tempfile.mkdtemp(prefix="worldharness-kit-")
    os.environ.setdefault("VK_ICD_FILENAMES", str(CONFIG_ROOT / "esi_vulkan_egl.json"))
    install_gpu_selection({"renderer_index": gpu, "uuid": uuid})
    from omnigibson import simulator
    isolate_texture_cache(simulator, os.environ["OMNIGIBSON_APPDATA_PATH"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    session = ESISession(source, seed=seed, grasp_mode=GripperControlConfig.load(CONFIG_ROOT / "esi_gripper.json").grasp_mode)
    session.public_task_text = instruction
    session.standby_until_agent = True
    session.agent_observation_config = ObservationConfig.load(CONFIG_ROOT / "esi_agent_observation.json")
    session.reuse_step_observations = session.serialization_cache = True
    try:
        session.reset()
        controller, executor = create_controller(session)
        metadata = control_metadata(controller, executor, instruction)
        options = {}
        if recording_mode:
            from .recording import prepare_video, video_server_options
            config = prepare_video(session, recording_mode)
            options = video_server_options(session, metadata, config, recording_dir)
        run_esi_control(session, metadata, controller, executor, port=port, preview_fps=0, **options)
    finally:
        session.close()
