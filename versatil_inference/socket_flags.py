"""Project-specific constants for MetaWorld simulation server."""

from enum import Enum


METAWORLD_GYM_ENVIRONMENT_ID = "Meta-World/custom-mt-envs"

DEFAULT_CLIENT_NAME = "unknown"


class MetaWorldGymKey(str, Enum):
    """Raw MetaWorld gymnasium observation and info keys."""

    AGENT_VIEW = "agent_view"
    AGENT_POS = "agent_pos"
    AGENT_GRIPPER = "agent_gripper"
    RAW_OBS = "raw_obs"
    FINAL_INFO = "final_info"
    FINAL_OBSERVATION = "final_observation"
    SUCCESS = "success"


class MetaWorldTrajectoryColumn(str, Enum):
    """Column names for trajectory CSV recording."""

    EE_POS_X = "ee_pos_x"
    EE_POS_Y = "ee_pos_y"
    EE_POS_Z = "ee_pos_z"
    GRIPPER = "gripper"


class BenchmarkName(str, Enum):
    """MetaWorld benchmark difficulty levels."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    VERY_HARD = "very_hard"
    MT50 = "mt50"
