"""MetaWorld-specific socket communication flags and keys."""
from enum import Enum


class MetaWorldRequestKeys(str, Enum):
    """JSON keys that may appear in a client request to the MetaWorld server."""
    ROUTE_NAME = "route_name"
    REQUEST_IMAGE = "request_image"
    REQUEST_AGENT_POS = "request_agent_pos"
    REQUEST_AGENT_GRIPPER = "request_agent_gripper"
    REQUEST_LANGUAGE_INSTRUCTION = "request_language_instruction"
    ROBOT_ACTIONS = "robot_actions"
    BENCHMARK_NAME = "benchmark_name"
    SEED = "seed"
    RESOLUTION = "resolution"
    NUM_TRIALS = "num_trials"
    OUTPUT_FOLDER = "output_folder"
    ENVIRONMENT_ID = "environment_id"
    ENVS_LIST = 'envs_list'


class MetaWorldResponseKeys(str, Enum):
    """JSON keys that may appear in a server response from the MetaWorld server."""
    STATUS = "status"
    ERROR_MSG = "error_msg"
    # Image observations
    IMAGE = "image"  # List of N images
    IMAGE_HEIGHT = "image_height"
    IMAGE_WIDTH = "image_width"
    COMPRESSION_TYPE = "compression_type"
    # Proprioceptive observations
    AGENT_POS = "agent_pos"  # (N, 3) end-effector position
    AGENT_GRIPPER = "agent_gripper" # (N, 1) gripper state
    LANGUAGE_INSTRUCTION = "language_instruction"  # List of N strings
    ENV_STEP_NUMBER = 'env_step_number'
    # Environment state
    ACTIVE_ENV_INDICES = "active_env_indices"  # Indices of active environments
    RESET_ENV_IDX = "reset_env_idx"  # Indices of environments that were reset
    ENVIRONMENT_ID = "environment_id"


class MetaWorldRoutes(str, Enum):
    """Legal route names for the MetaWorld server."""
    GET_OBSERVATION = "get_observation"
    SEND_ACTION = "send_action"
    CREATE = "create"


class MetaWorldStatus(str, Enum):
    """Possible values of the status field in a server response."""
    FINISHED = "FINISHED"
    ERROR = "ERROR"
    WAITING_ACTION = "WAITING_ACTION"
    CREATING_ENV = "CREATING_ENV"
    PROCESSING = "PROCESSING"
