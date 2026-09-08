"""ZMQ server for running MetaWorld simulation environments.

Accepts client connections and routes requests to vectorized MetaWorld
environments for policy evaluation.
"""

import json
import logging
import threading
from typing import Any

import numpy as np
from tso_robotics_sockets import (
    CompressionType,
    InferenceRequestKey,
    InferenceResponseKey,
    ServerRoute,
    ServerStatus,
    SocketServer,
    TransportKey,
    compress_array,
)
from metaworld.env_dict import (
    ALL_V3_ENVIRONMENTS,
    BENCHMARK_EASY_V3,
    BENCHMARK_HARD_V3,
    BENCHMARK_MEDIUM_V3,
    BENCHMARK_VERY_HARD_V3,
)
from versatil_constants.metaworld import MetaWorldCamera, MetaWorldProprioKey
from versatil_constants.shared import ActionComponent, ObsKey

from versatil_inference.environment import Environment
from versatil_inference.constants import DEFAULT_CLIENT_NAME, BenchmarkName

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


class MetaWorldServer(SocketServer):
    """ZMQ-based server for running MetaWorld simulation environments.

    Routes client requests to vectorized environments and returns
    observations, status updates, and reset signals.
    """

    def __init__(
        self,
        ip_address: str = "0.0.0.0",
        port: int = 5555,
        resolution: int = 480,
        compression_type: str = CompressionType.RAW.value,
        benchmark_name: str = "",
        seed: int = 0,
        num_trials_per_task: int = 10,
        output_folder: str = "",
        environments_list: list[str] | None = None,
        max_parallel_envs: int = 10,
        start_task_index: int = 0,
        prior_successes: int = 0,
        prior_episodes: int = 0,
    ):
        """Initialize the server and start environment creation in background.

        Args:
            ip_address: Address to bind the ZMQ socket.
            port: Port to bind the ZMQ socket.
            resolution: Image observation resolution (height and width).
            compression_type: Image compression method for responses.
            benchmark_name: MetaWorld benchmark difficulty level.
            seed: Random seed for environment initialization.
            num_trials_per_task: Number of evaluation episodes per task.
            output_folder: Directory for rollout recordings.
            environments_list: Explicit list of environment names to evaluate.
            max_parallel_envs: Maximum environments running simultaneously.
            start_task_index: Global task index to resume from (skip earlier tasks).
            prior_successes: Number of successes from previous run (for logging).
            prior_episodes: Number of episodes from previous run (for logging).
        """
        super().__init__(ip_address=ip_address, port=port)
        self.resolution = resolution
        self.compression_type = compression_type
        resolved_environments_list = self._resolve_environments_list(
            benchmark_name=benchmark_name,
            environments_list=environments_list,
        )
        self.environment = Environment(
            benchmark_id=benchmark_name,
            seed=seed,
            resolution=resolution,
            num_trials_per_task=num_trials_per_task,
            output_folder=output_folder,
            environments_list=resolved_environments_list,
            max_parallel_envs=max_parallel_envs,
            start_task_index=start_task_index,
            prior_successes=prior_successes,
            prior_episodes=prior_episodes,
        )
        self._register_routes()
        thread = threading.Thread(
            target=self._initialize_environment, daemon=True
        )
        thread.start()

    def _initialize_environment(self) -> None:
        """Initialize environments and expose failures to the client."""
        try:
            self.environment.initialize()
        except Exception:
            logging.exception("MetaWorld environment initialization failed")
            self.environment.current_status = ServerStatus.ERROR.value

    def _register_routes(self) -> None:
        """Register all request routes with the socket server."""
        self.add_route(
            ServerRoute.GET_OBSERVATION.value,
            self.handle_request,
            blocking=True,
        )
        self.add_route(
            ServerRoute.SEND_ACTION.value,
            self.handle_request,
            blocking=True,
        )
        self.add_route(
            ServerRoute.REGISTER_CLIENT.value,
            self.handle_request,
            blocking=True,
        )

    def _resolve_environments_list(
        self,
        benchmark_name: str,
        environments_list: list[str] | None,
    ) -> list[str]:
        """Resolve benchmark name or explicit list to environment names."""
        if environments_list:
            return environments_list
        match benchmark_name:
            case BenchmarkName.EASY.value:
                return list(BENCHMARK_EASY_V3.keys())
            case BenchmarkName.MEDIUM.value:
                return list(BENCHMARK_MEDIUM_V3.keys())
            case BenchmarkName.HARD.value:
                return list(BENCHMARK_HARD_V3.keys())
            case BenchmarkName.VERY_HARD.value:
                return list(BENCHMARK_VERY_HARD_V3.keys())
            case BenchmarkName.MT50.value:
                return list(ALL_V3_ENVIRONMENTS.keys())
            case _:
                return []

    def _handle_register_client(
        self, request_data: dict
    ) -> tuple[bool, dict]:
        """Store client name on the environment and return status."""
        client_name = request_data.get(
            InferenceRequestKey.CLIENT_NAME.value, DEFAULT_CLIENT_NAME
        )
        self.environment.client_name = client_name
        logging.info(f"Client connected: {client_name}")
        return True, {
            TransportKey.STATUS.value: (
                self.environment.current_status
            ),
        }

    def _handle_get_observation(
        self, request_data: dict
    ) -> tuple[bool, dict]:
        """Build multi-env observation response with only the requested keys."""
        environment = self.environment
        if environment.current_status != ServerStatus.WAITING_ACTION.value:
            return True, {
                TransportKey.STATUS.value: environment.current_status,
            }
        latest_observation = environment.get_latest_observation()
        if not latest_observation:
            return True, {
                TransportKey.STATUS.value: environment.current_status,
            }
        requested_keys = request_data.get(
            InferenceRequestKey.REQUESTED_KEYS.value, []
        )
        compression_type = request_data.get(
            InferenceRequestKey.COMPRESSION_TYPE.value,
            self.compression_type,
        )
        requested_keys_set = set(requested_keys)
        response: dict[str, Any] = {
            TransportKey.STATUS.value: environment.current_status,
            InferenceResponseKey.IMAGE_HEIGHT.value: int(
                environment.resolution
            ),
            InferenceResponseKey.IMAGE_WIDTH.value: int(
                environment.resolution
            ),
            InferenceResponseKey.RESET_ENVIRONMENT_INDICES.value: (
                environment.consume_reset_indices()
            ),
            InferenceResponseKey.TIMESTEP.value: {
                environment_index: latest_observation[environment_index][
                    InferenceResponseKey.TIMESTEP.value
                ]
                for environment_index in latest_observation
            },
        }
        for requested_key in requested_keys_set:
            match requested_key:
                case MetaWorldCamera.AGENTVIEW.value:
                    compressed_images = {}
                    for environment_index in latest_observation:
                        image = latest_observation[environment_index].get(
                            MetaWorldCamera.AGENTVIEW.value
                        )
                        if image is not None:
                            if image.dtype != np.uint8:
                                image = (image * 255).astype(np.uint8)
                            compressed_images[environment_index] = (
                                compress_array(
                                    image,
                                    method=compression_type,
                                    as_base64=True,
                                )
                            )
                    response[MetaWorldCamera.AGENTVIEW.value] = (
                        compressed_images
                    )
                case MetaWorldProprioKey.EE_POS_ACTION.value:
                    positions = {}
                    for environment_index in latest_observation:
                        position = latest_observation[
                            environment_index
                        ].get(MetaWorldProprioKey.EE_POS_ACTION.value)
                        if position is not None:
                            positions[environment_index] = position.tolist()
                    response[MetaWorldProprioKey.EE_POS_ACTION.value] = (
                        positions
                    )
                case MetaWorldProprioKey.GRIPPER_STATE_ACTION.value:
                    grippers = {}
                    for environment_index in latest_observation:
                        gripper = latest_observation[
                            environment_index
                        ].get(
                            MetaWorldProprioKey.GRIPPER_STATE_ACTION.value
                        )
                        if gripper is not None:
                            grippers[environment_index] = gripper.tolist()
                    response[
                        MetaWorldProprioKey.GRIPPER_STATE_ACTION.value
                    ] = grippers
                case ObsKey.LANGUAGE.value:
                    language_instructions = {}
                    for environment_index in latest_observation:
                        language_instructions[environment_index] = (
                            latest_observation[environment_index].get(
                                ObsKey.LANGUAGE.value,
                                "",
                            )
                        )
                    response[
                        ObsKey.LANGUAGE.value
                    ] = language_instructions
        return True, response

    def _handle_send_action(self, request_data: dict) -> tuple[bool, dict]:
        """Forward actions to the environment."""
        environment = self.environment
        if environment.current_status != ServerStatus.WAITING_ACTION.value:
            return True, {
                TransportKey.STATUS.value: environment.current_status,
            }
        raw_actions = request_data.get(
            InferenceRequestKey.ACTIONS.value, {}
        )
        actions = {
            int(key): self._flatten_action(structured_action=value)
            for key, value in raw_actions.items()
        }
        environment.step(actions=actions)
        return True, {
            TransportKey.STATUS.value: environment.current_status,
        }

    @staticmethod
    def _flatten_action(structured_action: dict[str, list[float]]) -> list[float]:
        """Flatten a structured action dict into the gym action format.

        Args:
            structured_action: Dict mapping ActionComponent values to action arrays.

        Returns:
            Flat action list in gym order: position, orientation, gripper.
        """
        flat: list[float] = []
        for component in (
            ActionComponent.POSITION.value,
            ActionComponent.ORIENTATION.value,
            ActionComponent.GRIPPER.value,
        ):
            if component in structured_action:
                flat.extend(structured_action[component])
        return flat

    def handle_request(self, request_data: dict) -> tuple[bool, dict]:
        """Dispatch request to the appropriate handler based on route."""
        route_name = request_data.get(
            TransportKey.ROUTE_NAME.value, None
        )
        match route_name:
            case ServerRoute.GET_OBSERVATION.value:
                return self._handle_get_observation(request_data)
            case ServerRoute.SEND_ACTION.value:
                return self._handle_send_action(request_data)
            case ServerRoute.REGISTER_CLIENT.value:
                return self._handle_register_client(request_data)
            case _:
                return False, {
                    TransportKey.ERROR_MSG.value: (
                        f"Unknown route: {route_name}"
                    ),
                }

    def handle_client_request(self) -> dict:
        """Receive a client request, dispatch it, and send the response."""
        message = self.reply_socket.recv_string()
        try:
            request = json.loads(message)
            success, response = self.handle_request(request)
            if not success:
                response[TransportKey.STATUS.value] = (
                    ServerStatus.ERROR.value
                )
        except Exception as error:
            logging.exception("MetaWorld request handler failed")
            response = {
                TransportKey.STATUS.value: ServerStatus.ERROR.value,
                TransportKey.ERROR_MSG.value: (
                    f"{type(error).__name__}: {error}"
                ),
            }
        self.reply_socket.send_string(json.dumps(response))
        if (
            response.get(TransportKey.STATUS.value)
            == ServerStatus.FINISHED.value
        ):
            self.environment.close()
        return response

    def shutdown(self) -> None:
        """Close the environment and shut down the server."""
        logging.info("Shutting down MetaWorldServer...")
        self.environment.close()
        logging.info("MetaWorldServer shut down complete.")
