"""ZMQ server for running MetaWorld simulation environments.

Accepts client connections and routes requests to vectorized MetaWorld
environments for policy evaluation.
"""

import json
import logging
import threading
from typing import Any

import numpy as np
from imitation_learning_toolkit.sockets.compression import (
    CompressionType,
    compress_array,
)
from imitation_learning_toolkit.sockets.server import SocketServer
from metaworld.env_dict import (
    ALL_V3_ENVIRONMENTS,
    BENCHMARK_EASY_V3,
    BENCHMARK_HARD_V3,
    BENCHMARK_MEDIUM_V3,
    BENCHMARK_VERY_HARD_V3,
)

from versatil_inference.environment import Environment
from versatil_inference.socket_flags import (
    DEFAULT_CLIENT_NAME,
    BenchmarkName,
    MetaWorldObservationKey,
    MetaWorldRequestKey,
    MetaWorldResponseKey,
    MetaWorldRoute,
    MetaWorldStatus,
)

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
        number_of_trials: int = 10,
        output_folder: str = "",
        environments_list: list[str] | None = None,
        max_parallel_envs: int = 10,
    ):
        """Initialize the server and start environment creation in background.

        Args:
            ip_address: Address to bind the ZMQ socket.
            port: Port to bind the ZMQ socket.
            resolution: Image observation resolution (height and width).
            compression_type: Image compression method for responses.
            benchmark_name: MetaWorld benchmark difficulty level.
            seed: Random seed for environment initialization.
            number_of_trials: Number of evaluation episodes per task.
            output_folder: Directory for rollout recordings.
            environments_list: Explicit list of environment names to evaluate.
            max_parallel_envs: Maximum environments running simultaneously.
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
            number_of_trials=number_of_trials,
            output_folder=output_folder,
            environments_list=resolved_environments_list,
            max_parallel_envs=max_parallel_envs,
        )
        self._register_routes()
        thread = threading.Thread(
            target=self.environment.initialize, daemon=True
        )
        thread.start()

    def _register_routes(self) -> None:
        """Register all request routes with the socket server."""
        self.add_route(
            MetaWorldRoute.GET_OBSERVATION.value,
            self.handle_request,
            blocking=True,
        )
        self.add_route(
            MetaWorldRoute.SEND_ACTION.value,
            self.handle_request,
            blocking=True,
        )
        self.add_route(
            MetaWorldRoute.REGISTER_CLIENT.value,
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
            MetaWorldRequestKey.CLIENT_NAME.value, DEFAULT_CLIENT_NAME
        )
        self.environment.client_name = client_name
        logging.info(f"Client connected: {client_name}")
        return True, {
            MetaWorldResponseKey.STATUS.value: (
                self.environment.current_status
            ),
        }

    def _handle_get_observation(
        self, request_data: dict
    ) -> tuple[bool, dict]:
        """Build multi-env observation response with only the requested keys."""
        environment = self.environment
        if environment.current_status != MetaWorldStatus.WAITING_ACTION.value:
            return True, {
                MetaWorldResponseKey.STATUS.value: environment.current_status,
            }
        latest_observation = environment.get_latest_observation()
        if not latest_observation:
            return True, {
                MetaWorldResponseKey.STATUS.value: environment.current_status,
            }
        requested_keys = request_data.get(
            MetaWorldRequestKey.REQUESTED_KEYS.value, []
        )
        compression_type = request_data.get(
            MetaWorldRequestKey.COMPRESSION_TYPE.value,
            self.compression_type,
        )
        requested_keys_set = set(requested_keys)
        response: dict[str, Any] = {
            MetaWorldResponseKey.STATUS.value: environment.current_status,
            MetaWorldResponseKey.IMAGE_HEIGHT.value: int(
                environment.resolution
            ),
            MetaWorldResponseKey.IMAGE_WIDTH.value: int(
                environment.resolution
            ),
            MetaWorldResponseKey.RESET_ENVIRONMENT_INDICES.value: (
                environment.consume_reset_indices()
            ),
            MetaWorldResponseKey.TIMESTEP.value: {
                environment_index: latest_observation[environment_index][
                    MetaWorldResponseKey.TIMESTEP.value
                ]
                for environment_index in latest_observation
            },
        }
        for requested_key in requested_keys_set:
            match requested_key:
                case MetaWorldObservationKey.AGENTVIEW.value:
                    compressed_images = {}
                    for environment_index in latest_observation:
                        image = latest_observation[environment_index].get(
                            MetaWorldObservationKey.AGENTVIEW.value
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
                    response[MetaWorldObservationKey.AGENTVIEW.value] = (
                        compressed_images
                    )
                case MetaWorldObservationKey.EE_POS_ACTION.value:
                    positions = {}
                    for environment_index in latest_observation:
                        position = latest_observation[
                            environment_index
                        ].get(MetaWorldObservationKey.EE_POS_ACTION.value)
                        if position is not None:
                            positions[environment_index] = position.tolist()
                    response[MetaWorldObservationKey.EE_POS_ACTION.value] = (
                        positions
                    )
                case MetaWorldObservationKey.GRIPPER_STATE_ACTION.value:
                    grippers = {}
                    for environment_index in latest_observation:
                        gripper = latest_observation[
                            environment_index
                        ].get(
                            MetaWorldObservationKey.GRIPPER_STATE_ACTION.value
                        )
                        if gripper is not None:
                            grippers[environment_index] = gripper.tolist()
                    response[
                        MetaWorldObservationKey.GRIPPER_STATE_ACTION.value
                    ] = grippers
                case MetaWorldObservationKey.LANGUAGE_INSTRUCTION.value:
                    language_instructions = {}
                    for environment_index in latest_observation:
                        language_instructions[environment_index] = (
                            latest_observation[environment_index].get(
                                MetaWorldObservationKey.LANGUAGE_INSTRUCTION.value,
                                "",
                            )
                        )
                    response[
                        MetaWorldObservationKey.LANGUAGE_INSTRUCTION.value
                    ] = language_instructions
        return True, response

    def _handle_send_action(self, request_data: dict) -> tuple[bool, dict]:
        """Forward actions to the environment."""
        environment = self.environment
        if environment.current_status != MetaWorldStatus.WAITING_ACTION.value:
            return True, {
                MetaWorldResponseKey.STATUS.value: environment.current_status,
            }
        raw_actions = request_data.get(
            MetaWorldRequestKey.ACTIONS.value, {}
        )
        actions = {int(key): value for key, value in raw_actions.items()}
        environment.step(actions=actions)
        return True, {
            MetaWorldResponseKey.STATUS.value: environment.current_status,
        }

    def handle_request(self, request_data: dict) -> tuple[bool, dict]:
        """Dispatch request to the appropriate handler based on route."""
        route_name = request_data.get(
            MetaWorldRequestKey.ROUTE_NAME.value, None
        )
        match route_name:
            case MetaWorldRoute.GET_OBSERVATION.value:
                return self._handle_get_observation(request_data)
            case MetaWorldRoute.SEND_ACTION.value:
                return self._handle_send_action(request_data)
            case MetaWorldRoute.REGISTER_CLIENT.value:
                return self._handle_register_client(request_data)
            case _:
                return False, {
                    MetaWorldResponseKey.ERROR_MSG.value: (
                        f"Unknown route: {route_name}"
                    ),
                }

    def handle_client_request(self) -> dict:
        """Receive a client request, dispatch it, and send the response."""
        message = self.reply_socket.recv_string()
        request = json.loads(message)
        success, response = self.handle_request(request)
        if not success:
            response[MetaWorldResponseKey.STATUS.value] = (
                MetaWorldStatus.ERROR.value
            )
        self.reply_socket.send_string(json.dumps(response))
        if (
            response.get(MetaWorldResponseKey.STATUS.value)
            == MetaWorldStatus.FINISHED.value
        ):
            self.environment.close()
        return response

    def shutdown(self) -> None:
        """Close the environment and shut down the server."""
        logging.info("Shutting down MetaWorldServer...")
        self.environment.close()
        logging.info("MetaWorldServer shut down complete.")