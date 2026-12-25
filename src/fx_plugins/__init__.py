from .ai_body_mask import AI_BODY_MASK_FX
from .camera_motion import CAMERA_MOTION_FX
from .glitch_cyber import GLITCH_CYBER_FX
from .light_color_luts import COLOR_LUTS, LIGHT_COLOR_FX
from .time_velocity import TIME_VELOCITY_FX
from .transitions_framing import TRANSITIONS_FRAMING_FX

ALL_FX_REGISTRY = {
    "time_velocity": TIME_VELOCITY_FX,
    "camera_motion": CAMERA_MOTION_FX,
    "ai_body_mask": AI_BODY_MASK_FX,
    "glitch_cyber": GLITCH_CYBER_FX,
    "light_color": LIGHT_COLOR_FX,
    "transitions_framing": TRANSITIONS_FRAMING_FX,
    "color_luts": list(COLOR_LUTS.keys()),
}

ALL_FX_FLAT = (
    TIME_VELOCITY_FX
    + CAMERA_MOTION_FX
    + AI_BODY_MASK_FX
    + GLITCH_CYBER_FX
    + LIGHT_COLOR_FX
    + TRANSITIONS_FRAMING_FX
)
