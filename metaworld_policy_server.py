"""MetaWorld Policy Server for running trained policies in MetaWorld simulation.

Modified with:
- --output-folder argument
- record frames → save .mp4 on episode end using cv2
- final results.csv with per-task + total success rate
"""
import json
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import cv2                         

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

from metaworld.env_dict import ALL_V3_ENVIRONMENTS, BENCHMARK_EASY_V3, BENCHMARK_MEDIUM_V3, BENCHMARK_HARD_V3, BENCHMARK_VERY_HARD_V3
import csv


class EpisodeRecorder:

    BUFFER_SIZE = 10

    def __init__(self, env_id, output_folder, language_instruction):
        self.language_instruction = language_instruction
        self.output_folder = output_folder
        self.safe_instruction = language_instruction.replace(" ", "_").replace("/", "-")
        self.frames_buffer = []
        self.states = []
        self.rewards = []
        self.writer = None
        self.filepath = None
        self.env_id = env_id
        self.num_saves = 0

    def _init_writer(self):
        output_dir = Path(self.output_folder)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{self.env_id}_unknown_{self.safe_instruction}_{self.num_saves}.mp4"
        self.filepath = output_dir / filename
        h, w = self.frames_buffer[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(self.filepath), fourcc, 30, (w, h))

    def _flush_buffer(self):
        if not self.frames_buffer:
            return
        if self.writer is None:
            self._init_writer()
        for frame in self.frames_buffer:
            if frame.dtype != np.uint8:
                frame = (frame * 255).astype(np.uint8)
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            self.writer.write(bgr)
        self.frames_buffer = []

    def add_observation(self, frame, state, reward):
        self.frames_buffer.append(frame)
        self.states.append(state)
        self.rewards.append(reward)
        if len(self.frames_buffer) >= self.BUFFER_SIZE:
            self._flush_buffer()

    def reset(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        self.frames_buffer = []
        self.states = []
        self.rewards = []
        self.filepath = None

    def save(self, was_success):
        if not self.frames_buffer and self.writer is None:
            return

        self._flush_buffer()
        self.writer.release()
        self.writer = None

        output_dir = Path(self.output_folder)
        result = "success" if was_success else "fail"

        new_filename = f"{self.env_id}_{result}_{self.safe_instruction}_{self.num_saves}.mp4"
        new_filepath = output_dir / new_filename
        self.filepath.rename(new_filepath)

        states_filename = f"{self.env_id}_{result}_{self.safe_instruction}_{self.num_saves}_states.npy"
        np.save(output_dir / states_filename, np.array(self.states))

        rewards_filename = f"{self.env_id}_{result}_{self.safe_instruction}_{self.num_saves}_rewards.npy"
        np.save(output_dir / rewards_filename, np.array(self.rewards))

        self.filepath = None
        self.num_saves += 1


class Environment:

    # the benchmark_id is used for referencing the benchmark belonging to a model
    def __init__(self, benchmark_id, seed, resolution, num_trials, output_folder, vector_strategy='sync', environments_list=None):

        self.environments_list = environments_list or []

        logging.info(f"Creating vectorized environment for {self.environments_list}...")

        self.current_status = MetaWorldStatus.CREATING_ENV.value

        self.seed = seed
        self.benchmark_id = benchmark_id
        self.num_trials = num_trials
        self.output_folder = output_folder
        self.vector_strategy = vector_strategy
        self.resolution = resolution
        self.vec_env = None

    def _init_environments(self):
        self.vec_env = gym.make_vec(
            f'Meta-World/custom-mt-envs',
            envs_list=self.environments_list,
            use_benchmark_wrapper=True,
            vector_strategy=self.vector_strategy,
            seed=self.seed,
            width=self.resolution,
            height=self.resolution
        )

        self.num_envs = len(self.environments_list)

        self.latest_observation = None
        self.active_environments = [True]*self.num_envs
        self.steps_counts = [0]*self.num_envs
        self.number_of_resets = [0]*self.num_envs
        self.environments_successes = [0]*self.num_envs
        self.recorders = [EpisodeRecorder( self.benchmark_id, self.output_folder, TASK_DESCRIPTIONS[env_name]) for env_name in self.environments_list]

        self._reset_all_envs()

        self.current_status = MetaWorldStatus.WAITING_ACTION.value

    def _reset_all_envs(self) -> dict:
        if self.vec_env is None:
            raise RuntimeError("Vectorized environment not initialized.")

        obs, _ = self.vec_env.reset(seed=self.seed)

        for i in range(self.num_envs):
            self.recorders[i].add_observation(obs['agent_view'][i], obs['raw_obs'][i], 0.0)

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
                "language_instruction": TASK_DESCRIPTIONS[self.environments_list[i]]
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
        
        if self.current_status == MetaWorldStatus.FINISHED.value:
            return {}
        
        self.current_status = MetaWorldStatus.PROCESSING.value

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
                    self.recorders[env_idx].add_observation(obs['agent_view'][env_idx], obs['raw_obs'][env_idx], 0.0)
            else:
                self.steps_counts[env_idx] += 1
                self.recorders[env_idx].add_observation(obs['agent_view'][env_idx], obs['raw_obs'][env_idx], rewards[env_idx])
        
        self.latest_observation = self._unbatch_obs(obs)

        active_indexes = self._get_active_envs_indexes()
        self.current_status = MetaWorldStatus.WAITING_ACTION.value if len(active_indexes) > 0 else MetaWorldStatus.FINISHED.value

        if self.current_status == MetaWorldStatus.FINISHED.value:
            self._write_results_csv()

        return self.get_latest_observation()
    
    def _write_results_csv(self):

        benchmarks = {
            "easy": set(BENCHMARK_EASY_V3.keys()),
            "medium": set(BENCHMARK_MEDIUM_V3.keys()),
            "hard": set(BENCHMARK_HARD_V3.keys()),
            "very_hard": set(BENCHMARK_VERY_HARD_V3.keys()),
        }

        output_dir = Path(self.output_folder)
        output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = output_dir / f"{self.benchmark_id}_results.csv"

        # Build per-env data
        env_data = []
        for i, env_name in enumerate(self.environments_list):
            successes = self.environments_successes[i]
            trials = self.number_of_resets[i]
            sr = successes / trials if trials > 0 else 0.0
            env_data.append((env_name, successes, trials, sr))

        # Classify envs into benchmarks and compute per-benchmark mean SR
        benchmark_results = {}
        for bm_name, bm_envs in benchmarks.items():
            matching = [(name, succ, tri, sr) for name, succ, tri, sr in env_data if name in bm_envs]
            if matching:
                total_succ = sum(s for _, s, _, _ in matching)
                total_tri = sum(t for _, _, t, _ in matching)
                mean_sr = sum(sr for _, _, _, sr in matching) / len(matching)
                benchmark_results[bm_name] = (total_succ, total_tri, mean_sr)

        # Overall (mean of per-env success rates)
        total_succ = sum(s for _, s, _, _ in env_data)
        total_tri = sum(t for _, _, t, _ in env_data)
        overall_sr = sum(sr for _, _, _, sr in env_data) / len(env_data) if env_data else 0.0

        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["environment_name", "num_success/num_trials", "success_rate"])
            for name, succ, tri, sr in env_data:
                writer.writerow([name, f"{succ}/{tri}", f"{sr:.4f}"])

            if benchmark_results:
                writer.writerow([])
                for bm_name, (bm_succ, bm_tri, bm_sr) in benchmark_results.items():
                    writer.writerow([bm_name, f"{bm_succ}/{bm_tri}", f"{bm_sr:.4f}"])

            writer.writerow([])
            writer.writerow(["overall", f"{total_succ}/{total_tri}", f"{overall_sr:.4f}"])

        logging.info(f"Results saved to {csv_path}")

    def close(self):
        if self.vec_env is not None:
            self.vec_env.close()
        

class MetaWorldServer(SocketServer):
    """ZMQ-based server for running MetaWorld simulation environments."""

    def __init__(
        self,
        #benchmark_name: Literal["easy", "medium", "hard", "very_hard", "mt50"] = "easy",
        ip_address: str = "127.0.0.1",
        port: int = 5555,
        resolution: int = 480,
        max_workers: int = 4,
        compression_type: str = CompressionType.RAW.value,
    ):
        super().__init__(ip_address=ip_address, port=port, max_workers=max_workers)
        self.resolution = resolution
        self.compression_type = compression_type
        
        self.environments = {}
        self._register_routes()

    def create_new_environment(self, environments_list, seed, resolution, num_trials, output_folder):
        id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        environment = Environment(
            id,
            seed,
            resolution,
            num_trials,
            output_folder,
            environments_list=environments_list
        )
        return id, environment

    def _register_routes(self) -> None:
        self.add_route(MetaWorldRoutes.GET_OBSERVATION.value, self.handle_request, blocking=False)
        self.add_route(MetaWorldRoutes.SEND_ACTION.value, self.handle_request, blocking=False)
        self.add_route(MetaWorldRoutes.CREATE.value, self.handle_request, blocking=False)

    def _handle_create(self, request_data: dict) -> tuple[bool, dict]:
        benchmark_name = request_data.get(MetaWorldRequestKeys.BENCHMARK_NAME.value, '')
        environments_list = request_data.get(MetaWorldRequestKeys.ENVS_LIST.value, [])

        if benchmark_name == 'easy':
            environments_list = list(BENCHMARK_EASY_V3.keys())
        elif benchmark_name == 'medium':
            environments_list = list(BENCHMARK_MEDIUM_V3.keys())
        elif benchmark_name == 'hard':
            environments_list = list(BENCHMARK_HARD_V3.keys())
        elif benchmark_name == 'very_hard':
            environments_list = list(BENCHMARK_VERY_HARD_V3.keys())
        elif benchmark_name == 'mt50':
            environments_list = list(ALL_V3_ENVIRONMENTS.keys())

        if not environments_list:
            return False, {
                MetaWorldResponseKeys.STATUS.value: MetaWorldStatus.ERROR.value,
                MetaWorldResponseKeys.ERROR_MSG.value: "No environments specified. Provide 'benchmark_name' or 'envs_list'.",
            }

        seed = request_data.get(MetaWorldRequestKeys.SEED.value, 0)
        resolution = request_data.get(MetaWorldRequestKeys.RESOLUTION.value, 480)
        num_trials = request_data.get(MetaWorldRequestKeys.NUM_TRIALS.value, 10)
        output_folder = request_data.get(MetaWorldRequestKeys.OUTPUT_FOLDER.value)

        env_id, environment = self.create_new_environment(
            environments_list, seed, resolution, num_trials, output_folder
        )
        self.environments[env_id] = environment

        thread = threading.Thread(target=environment._init_environments, daemon=True)
        thread.start()

        response = {
            MetaWorldResponseKeys.STATUS.value: MetaWorldStatus.CREATING_ENV.value,
            MetaWorldResponseKeys.ENVIRONMENT_ID.value: env_id,
        }

        return True, response

    def _handle_get_observation(self, request_data: dict) -> tuple[bool, dict]:
        env_id = request_data.get(MetaWorldRequestKeys.ENVIRONMENT_ID.value)

        if env_id not in self.environments:
            return False, {
                MetaWorldResponseKeys.STATUS.value: MetaWorldStatus.ERROR.value,
                MetaWorldResponseKeys.ERROR_MSG.value: f"Environment '{env_id}' not found.",
            }

        environment = self.environments[env_id]

        if environment.current_status != MetaWorldStatus.WAITING_ACTION.value:
            return True, {
                MetaWorldResponseKeys.STATUS.value: environment.current_status,
            }

        latest_observation = environment.get_latest_observation()

        response: dict[str, Any] = {
            MetaWorldResponseKeys.ENVIRONMENT_ID.value: env_id,
            MetaWorldResponseKeys.STATUS.value: environment.current_status,
            MetaWorldResponseKeys.IMAGE_HEIGHT.value: int(environment.resolution),
            MetaWorldResponseKeys.IMAGE_WIDTH.value: int(environment.resolution),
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
        env_id = request_data.get(MetaWorldRequestKeys.ENVIRONMENT_ID.value)

        if env_id not in self.environments:
            return False, {
                MetaWorldResponseKeys.STATUS.value: MetaWorldStatus.ERROR.value,
                MetaWorldResponseKeys.ERROR_MSG.value: f"Environment '{env_id}' not found.",
            }

        environment = self.environments[env_id]

        if environment.current_status != MetaWorldStatus.WAITING_ACTION.value:
            return True, {
                MetaWorldResponseKeys.STATUS.value: environment.current_status,
            }

        raw_actions = request_data.get(MetaWorldRequestKeys.ROBOT_ACTIONS.value, {})
        actions = {int(k): v for k, v in raw_actions.items()}

        environment.current_status = MetaWorldStatus.PROCESSING.value
        thread = threading.Thread(target=environment.step, args=(actions,), daemon=True)
        thread.start()

        response: dict[str, Any] = {
            MetaWorldResponseKeys.ENVIRONMENT_ID.value: env_id,
            MetaWorldResponseKeys.STATUS.value: MetaWorldStatus.PROCESSING.value,
        }

        return True, response

    def handle_request(self, request_data: dict) -> tuple[bool, dict]:
        route_name = request_data.get(MetaWorldRequestKeys.ROUTE_NAME.value, None)
        if route_name == MetaWorldRoutes.GET_OBSERVATION.value:
            return self._handle_get_observation(request_data)
        elif route_name == MetaWorldRoutes.SEND_ACTION.value:
            return self._handle_send_action(request_data)
        elif route_name == MetaWorldRoutes.CREATE.value:
            return self._handle_create(request_data)
        else:
            return False, {
                MetaWorldResponseKeys.ERROR_MSG.value: f"Unknown route: {route_name}"
            }

    def handle_client_request(self) -> tuple[str, np.ndarray, np.ndarray]:
        message = self.reply_socket.recv_string()
        request = json.loads(message)
        success, response = self.handle_request(request)
        if not success:
            response[MetaWorldResponseKeys.STATUS.value] = MetaWorldStatus.ERROR.value
        self.reply_socket.send_string(json.dumps(response))

        if response.get(MetaWorldResponseKeys.STATUS.value) == MetaWorldStatus.FINISHED.value:
            env_id = request.get(MetaWorldRequestKeys.ENVIRONMENT_ID.value)
            if env_id and env_id in self.environments:
                self.environments[env_id].close()
                del self.environments[env_id]

        return response

    def shutdown(self) -> None:
        logging.info("Shutting down MetaWorldServer...")
        for env_id, environment in self.environments.items():
            environment.close()
        logging.info("MetaWorldServer shut down complete.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MetaWorld Policy Server")
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--compression", type=str, default="raw",
                        choices=["raw", "jpeg", "png"])

    args = parser.parse_args()

    server = MetaWorldServer(                   
        ip_address=args.ip,
        port=args.port,
        compression_type=args.compression,
    )

    try:
        logging.info("Server ready. Waiting for client connections...")
        while True:
            response = server.handle_client_request()
            #if response[MetaWorldResponseKeys.STATUS.value] == MetaWorldStatus.FINISHED.value:
            #    logging.info("All environments have reached max resets. Shutting down.")
            #    break
    except KeyboardInterrupt:
        logging.info("Interrupted by user")
    finally:
        server.shutdown()