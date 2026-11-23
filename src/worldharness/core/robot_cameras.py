"""Fixed names and ordering of the eight R1-mounted RGB views."""

ROBOT_CAMERA_LABELS = {
    "agentview_rgb": "R1 head RGB",
    "wrist_rgb": "R1 left wrist RGB",
    "right_wrist_rgb": "R1 right wrist RGB",
    "chassis_front_left_rgb": "R1 chassis front left RGB",
    "chassis_front_right_rgb": "R1 chassis front right RGB",
    "chassis_left_rgb": "R1 chassis left RGB",
    "chassis_right_rgb": "R1 chassis right RGB",
    "chassis_rear_rgb": "R1 chassis rear RGB",
}
ADDITIONAL_RGB_NAMES = tuple(ROBOT_CAMERA_LABELS)[2:]
RGB_TO_VIEW = {"agentview_rgb": "head", "wrist_rgb": "wrist",
               **{name: name.removesuffix("_rgb") for name in ADDITIONAL_RGB_NAMES}}
