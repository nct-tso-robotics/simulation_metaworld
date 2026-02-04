"""MetaWorld-specific socket communication flags and keys."""
from enum import Enum


class MetaWorldRequestKeys(str, Enum):
    """JSON keys that may appear in a client request to the MetaWorld server."""
    ROUTE_NAME = "route_name"
    ROBOT_ACTIONS = "robot_actions"  # Shape: (N, 4) - position delta (3) + gripper (1)
    REQUEST_IMAGE = "request_image"
    REQUEST_AGENT_POS = "request_agent_pos"
    REQUEST_LANGUAGE_INSTRUCTION = "request_language_instruction"
    COMPRESSION_TYPE = "compression_type"


class MetaWorldResponseKeys(str, Enum):
    """JSON keys that may appear in a server response from the MetaWorld server."""
    STATUS = "status"
    ERROR_MSG = "error_msg"
    RESULT = "result"
    # Image observations
    IMAGE = "image"  # List of N images
    # Proprioceptive observations
    AGENT_POS = "agent_pos"  # (N, 4) end-effector position + gripper
    LANGUAGE_INSTRUCTION = "language_instruction"  # List of N strings
    DONE = "done"  # (N,) boolean array
    SUCCESS = "success"  # (N,) boolean array
    REWARD = "reward"  # (N,) float array
    TIMESTEP = "timestep"  # (N,) int array
    MAX_TIMESTEPS = "max_timesteps"
    COMPRESSION_TYPE = "compression_type"
    IMAGE_HEIGHT = "image_height"
    IMAGE_WIDTH = "image_width"
    NUM_ENVS = "num_envs"
    RESET_COUNTS = "reset_counts"  # (N,) int array - how many times each env has been reset
    ENV_NAMES = "env_names"  # List of N environment names
    ACTIVE_ENV_INDICES = "active_env_indices"  # Indices of active environments (maps action order to env index)
    RESET_ENV_IDX = "reset_env_idx"


class MetaWorldRoutes(str, Enum):
    """Legal route names for the MetaWorld server."""
    TASK_STATUS = "task_status"
    GET_OBSERVATION = "get_observation"
    SEND_ACTION = "send_action"


class MetaWorldStatus(str, Enum):
    """Possible values of the status field in a server response."""
    FINISHED = "FINISHED"
    ERROR = "ERROR"
    WAITING_ACTION = "WAITING_ACTION"
