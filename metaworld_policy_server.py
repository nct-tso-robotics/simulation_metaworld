"""MetaWorld Policy Server for running trained policies in MetaWorld simulation.

Modified with:
- --output-folder argument
- record frames → save .mp4 on episode end using cv2
- final results.csv with per-task + total success rate
"""
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
import numpy as np
import cv2                         

from metaworld import (
    BenchmarkEasy,
    BenchmarkMedium,
    BenchmarkHard,
    BenchmarkVeryHard,
    MT50
)

from imitation_learning_toolkit.sockets.compression import CompressionType, compress_array
from imitation_learning_toolkit.sockets.server import SocketServer
from metaworld.env_dict import TASK_DESCRIPTIONS

from metaworld_socket_flags import (
    MetaWorldRequestKeys,
    MetaWorldResponseKeys,
    MetaWorldRoutes,
    MetaWorldStatus,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

# Mapping from benchmark name to class and default number of tasks
BENCHMARK_CLASSES = {
    "easy": BenchmarkEasy,
    "medium": BenchmarkMedium,
    "hard": BenchmarkHard,
    "very_hard": BenchmarkVeryHard,
    "mt50": MT50,
}

BENCHMARK_ENV_IDS = {
    "easy": "BenchmarkEasy",
    "medium": "BenchmarkMedium",
    "hard": "BenchmarkHard",
    "very_hard": "BenchmarkVeryHard",
    "mt50": "MT50"
}

class EpisodeRecorder:

    def __init__(self, output_folder, language_instruction):
        self.language_instruction = language_instruction
        self.output_folder = output_folder
        self.frames = []
        self.states = []
    
    def add_observation(self, frame, state):
        self.frames.append(frame)
        self.states.append(state)
    
    def reset(self):
        self.frames = []
        self.states = []

    def save(self, was_success):
        if not self.frames:
            return

        output_dir = Path(self.output_folder)
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        result = "success" if was_success else "fail"
        safe_instruction = self.language_instruction.replace(" ", "_").replace("/", "-")
        filename = f"{timestamp}_{result}_{safe_instruction}.mp4"

        filepath = output_dir / filename
        h, w = self.frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(filepath), fourcc, 30, (w, h))

        for frame in self.frames:
            if frame.dtype != np.uint8:
                frame = (frame * 255).astype(np.uint8)
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            writer.write(bgr)

        writer.release()

        states_filename = f"{timestamp}_{result}_{safe_instruction}.npy"
        np.save(output_dir / states_filename, np.array(self.states))


class Environment:

    # the benchmark_id is used for referencing the benchmark belonging to a model
    def __init__(self, benchmark_id, benchmark_name, seed, resolution, num_trials, output_folder, vector_strategy='sync'):
        
        logging.info(f"Creating vectorized environment for {benchmark_name}...")

        self.seed = seed
        self.benchmark_id = benchmark_id
        self.benchmark_name = benchmark_name
        self.num_trials = num_trials
        self.output_folder = output_folder

        self.vec_env = gym.make_vec(
            f'Meta-World/{BENCHMARK_ENV_IDS[self.benchmark_name]}',
            use_benchmark_wrapper=True,
            vector_strategy=vector_strategy,
            seed=seed,
            width=resolution,
            height=resolution
        )

        env_class = BENCHMARK_CLASSES[benchmark_name]
        benchmark = env_class(seed=self.seed)
        self.env_names = list(benchmark.train_classes.keys())
        self.num_envs = len(self.env_names)

        self.latest_observation = None
        self.active_environments = [True]*self.num_envs
        self.steps_counts = [0]*self.num_envs
        self.number_of_resets = [0]*self.num_envs
        self.environments_successes = [0]*self.num_envs
        self.recorders = [EpisodeRecorder(output_folder, TASK_DESCRIPTIONS[env_name]) for env_name in self.env_names]

        self._initial_envs_reset()

    def _initial_envs_reset(self) -> dict:
        if self.vec_env is None:
            raise RuntimeError("Vectorized environment not initialized.")

        obs, _ = self.vec_env.reset(seed=self.seed)

        for i in range(self.num_envs):
            self.recorders[i].add_observation(obs['agent_view'][i], obs['raw_obs'][i])

        self.latest_observation = self._unbatch_obs(obs)
        return self.latest_observation

    def _unbatch_obs(self, obs: dict) -> dict[int, dict]:
        active_indices = self._get_active_envs_indexes()
        result = {}
        for i in active_indices:
            result[i] = {
                "agent_view": obs["agent_view"][i] if "agent_view" in obs else None,
                "agent_pos": obs["agent_pos"][i] if "agent_pos" in obs else None,
                "agent_gripper": obs["agent_gripper"][i] if "agent_gripper" in obs else None,
                "language_instruction": TASK_DESCRIPTIONS[self.env_names[i]]
            }
        return result
    
    def _get_active_envs_indexes(self):
        return [i for i, is_active in enumerate(self.active_environments) if is_active]
    
    def _has_env_hit_max_trials(self, env_idx):
        return self.number_of_resets[env_idx] >= self.num_trials

    def get_latest_observation(self):

        latest_observation = self.latest_observation.copy()
        for key in list(latest_observation.keys()):
            latest_observation[key]['step_number'] = self.steps_counts[key]
        
        return latest_observation

    def step(self, actions: dict[int, np.array]):
        all_envs_actions = []
        for i in range(self.num_envs):
            action = actions[i] if i in actions else np.zeros(4)
            all_envs_actions.append(action)
        all_envs_actions = np.array(all_envs_actions)

        obs, rewards, terminateds, truncateds, infos = self.vec_env.step(all_envs_actions)

        active_indexes = self._get_active_envs_indexes()

        for env_idx in active_indexes:
            done = terminateds[env_idx] or truncateds[env_idx]
            
            if done: # the environment got auto-reset
                self.steps_counts[env_idx] = 0
                self.number_of_resets[env_idx] += 1

                success = False
                if "final_info" in infos:
                    success = infos['final_info']['success'][env_idx]
                    self.environments_successes[env_idx] += int(success)

                self.recorders[env_idx].save(success)

                if self._has_env_hit_max_trials(env_idx):
                    self.active_environments[env_idx] = False
                    self.recorders[env_idx] = None # free resources
                else:
                    self.recorders[env_idx].reset()
                    self.recorders[env_idx].add_observation(obs['agent_view'][env_idx], obs['raw_obs'][env_idx])
            else:
                self.steps_counts[env_idx] += 1    
                self.recorders[env_idx].add_observation(obs['agent_view'][env_idx], obs['raw_obs'][env_idx])
        
        self.latest_observation = self._unbatch_obs(obs)

        return self.get_latest_observation()
    
    def close(self):
        if self.vec_env is not None:
            self.vec_env.close()
            

        

class MetaWorldServer(SocketServer):
    """ZMQ-based server for running MetaWorld simulation environments."""

    def __init__(
        self,
        benchmark_name: Literal["easy", "medium", "hard", "very_hard", "mt50"] = "easy",
        output_folder: str = None,                           
        ip_address: str = "127.0.0.1",
        port: int = 5555,
        resolution: int = 480,
        max_workers: int = 4,
        compression_type: str = CompressionType.RAW.value,
        seed: int = 0,
        max_resets_per_env: int = 10,
    ):
        super().__init__(ip_address=ip_address, port=port, max_workers=max_workers)
        self.resolution = resolution
        self.compression_type = compression_type
        self.environment = Environment(
            "example",
            benchmark_name,
            seed,
            resolution,
            max_resets_per_env,
            output_folder
        )

        self._register_routes()

        logging.info(f"MetaWorldServer initialized on tcp://{ip_address}:{port}")
        logging.info(
            f"Benchmark: {benchmark_name}, "
            f"Resolution: {resolution}, Max resets per env: {max_resets_per_env}"
        )

    def _register_routes(self) -> None:
        self.add_route(MetaWorldRoutes.GET_OBSERVATION.value, self.handle_request, blocking=True)
        self.add_route(MetaWorldRoutes.SEND_ACTION.value, self.handle_request, blocking=True)


    def _handle_get_observation(self, request_data: dict) -> tuple[bool, dict]:
        latest_observation = self.environment.get_latest_observation()

        response: dict[str, Any] = {
            MetaWorldResponseKeys.STATUS.value: MetaWorldStatus.FINISHED.value if len(latest_observation) == 0 else MetaWorldStatus.WAITING_ACTION.value,
            MetaWorldResponseKeys.IMAGE_HEIGHT.value: int(self.resolution),
            MetaWorldResponseKeys.IMAGE_WIDTH.value: int(self.resolution),
            MetaWorldResponseKeys.ENV_STEP_NUMBER.value: { key: latest_observation[key]['step_number'] for key in latest_observation}
        }

        requests_img = request_data.get(MetaWorldRequestKeys.REQUEST_IMAGE.value, True)
            
        compressed_imgs = {}
        agents_pos = {}
        agents_gripper = {}
        language_instructions = {}
        for key in latest_observation:
            img = latest_observation[key]['agent_view']

            if requests_img:
                compressed_img = compress_array(img, method=self.compression_type, as_base64=True)
                compressed_imgs[key] = compressed_img
            
            agents_pos[key] = latest_observation[key]['agent_pos'].tolist()
            agents_gripper[key] = latest_observation[key]['agent_gripper'].tolist()
            language_instructions[key] = latest_observation[key]['language_instruction']

        if requests_img:
            response[MetaWorldResponseKeys.IMAGE.value] = compressed_imgs

        if request_data.get(MetaWorldRequestKeys.REQUEST_AGENT_POS.value, True):
            response[MetaWorldResponseKeys.AGENT_POS.value] = agents_pos
        
        if request_data.get(MetaWorldRequestKeys.REQUEST_AGENT_GRIPPER.value, True):
            response[MetaWorldResponseKeys.AGENT_GRIPPER.value] = agents_gripper
                

        if request_data.get(MetaWorldRequestKeys.REQUEST_LANGUAGE_INSTRUCTION.value, True):
            response[MetaWorldResponseKeys.LANGUAGE_INSTRUCTION.value] = language_instructions

        return True, response

    def _handle_send_action(self, request_data: dict) -> tuple[bool, dict]:
        actions = request_data.get(MetaWorldRequestKeys.ROBOT_ACTIONS.value, None)
        latest_observation = self.environment.step(actions)

        response: dict[str, Any] = {
            MetaWorldResponseKeys.STATUS.value: MetaWorldStatus.FINISHED.value if len(latest_observation) == 0 else MetaWorldStatus.WAITING_ACTION.value,
        }

        return True, response

    def handle_request(self, request_data: dict) -> tuple[bool, dict]:
        route_name = request_data.get(MetaWorldRequestKeys.ROUTE_NAME.value, None)
        if route_name == MetaWorldRoutes.GET_OBSERVATION.value:
            return self._handle_get_observation(request_data)
        elif route_name == MetaWorldRoutes.SEND_ACTION.value:
            return self._handle_send_action(request_data)
        else:
            return False, {
                MetaWorldResponseKeys.ERROR_MSG.value: f"Unknown route: {route_name}"
            }

    def handle_client_request(self) -> tuple[str, np.ndarray, np.ndarray]:
        message = self.reply_socket.recv_string()
        request = json.loads(message)
        route = request.get(MetaWorldRequestKeys.ROUTE_NAME.value)
        success, response = self.handle_request(request)
        if not success:
            response[MetaWorldResponseKeys.STATUS.value] = MetaWorldStatus.ERROR.value
        self.reply_socket.send_string(json.dumps(response))
        return response

    def shutdown(self) -> None:
        logging.info("Shutting down MetaWorldServer...")
        self.environment.close()
        logging.info("MetaWorldServer shut down complete.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MetaWorld Policy Server")
    parser.add_argument("--benchmark", type=str, default="easy",
                        choices=["easy", "medium", "hard", "very_hard", "mt50"])
    parser.add_argument("--output-folder", type=str, required=True)  
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--resolution", type=int, default=480)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-trials", type=int, default=10)
    parser.add_argument("--compression", type=str, default="raw",
                        choices=["raw", "jpeg", "png"])

    args = parser.parse_args()

    server = MetaWorldServer(
        benchmark_name=args.benchmark,
        output_folder=args.output_folder,                         
        ip_address=args.ip,
        port=args.port,
        resolution=args.resolution,
        seed=args.seed,
        max_resets_per_env=args.num_trials,
        compression_type=args.compression,
    )

    try:
        logging.info("Server ready. Waiting for client connections...")
        while True:
            response = server.handle_client_request()
            if response[MetaWorldResponseKeys.STATUS.value] == MetaWorldStatus.FINISHED.value:
                logging.info("All environments have reached max resets. Shutting down.")
                break
    except KeyboardInterrupt:
        logging.info("Interrupted by user")
    finally:
        server.shutdown()