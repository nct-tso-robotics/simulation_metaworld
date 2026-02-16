"""Socket communication flags for MetaWorld simulation server."""

from enum import Enum


METAWORLD_GYM_ENVIRONMENT_ID = "Meta-World/custom-mt-envs"

DEFAULT_CLIENT_NAME = "unknown"


class MetaWorldRoute(str, Enum):
    """Route names for the MetaWorld server."""

    GET_OBSERVATION = "get_observation"
    SEND_ACTION = "send_action"
    REGISTER_CLIENT = "register_client"


class MetaWorldStatus(str, Enum):
    """Status values in server responses."""

    FINISHED = "FINISHED"
    ERROR = "ERROR"
    WAITING_ACTION = "WAITING_ACTION"
    CREATING_ENV = "CREATING_ENV"
    PROCESSING = "PROCESSING"


class MetaWorldResponseKey(str, Enum):
    """Response keys in server responses."""

    STATUS = "status"
    ERROR_MSG = "error_msg"
    RESET_ENVIRONMENT_INDICES = "reset_environment_indices"
    TIMESTEP = "timestep"
    IMAGE_HEIGHT = "image_height"
    IMAGE_WIDTH = "image_width"


class MetaWorldRequestKey(str, Enum):
    """Request keys in client requests."""

    ROUTE_NAME = "route_name"
    REQUESTED_KEYS = "requested_keys"
    ACTIONS = "actions"
    CLIENT_NAME = "client_name"
    COMPRESSION_TYPE = "compression_type"


class MetaWorldObservationKey(str, Enum):
    """Observation keys matching VersatIL metadata."""

    AGENTVIEW = "agentview_rgb"
    EE_POS_ACTION = "ee_pos_action"
    GRIPPER_STATE_ACTION = "gripper_state_action"
    LANGUAGE_INSTRUCTION = "language_instruction"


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