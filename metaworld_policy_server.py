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

import metaworld
from metaworld import (
    BenchmarkEasy,
    BenchmarkMedium,
    BenchmarkHard,
    BenchmarkVeryHard,
    MT50
)

from imitation_learning_toolkit.sockets.compression import CompressionType, compress_array
from imitation_learning_toolkit.sockets.server import SocketServer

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
BENCHMARK_CONFIG = {
    "easy": {"class": BenchmarkEasy,  "max_steps": 500},
    "medium": {"class": BenchmarkMedium,  "max_steps": 500},
    "hard": {"class": BenchmarkHard,  "max_steps": 500},
    "very_hard": {"class": BenchmarkVeryHard, "max_steps": 500},
    "mt50": {"class": MT50, "max_steps": 50}
}


class VectorizedEpisodeState:
    """Tracks the current episode state for all environments."""

    def __init__(
        self,
        num_envs: int,
        max_timesteps: int = 500,
        max_resets_per_env: int = 100,
        env_names: list[str] | None = None,
    ):
        self.num_envs = num_envs
        self.max_timesteps = max_timesteps
        self.max_resets_per_env = max_resets_per_env
        self.env_names = env_names if env_names is not None else []

        # Initialize arrays based on num_envs
        self.timesteps = np.zeros(num_envs, dtype=np.int32)
        self.dones = np.zeros(num_envs, dtype=bool)
        self.successes = np.zeros(num_envs, dtype=np.int32)
        self.trials = np.zeros(num_envs, dtype=np.int32)              
        self.reset_counts = np.zeros(num_envs, dtype=np.int32)
        self.active = np.ones(num_envs, dtype=bool)  # All active initially

        self.frame_buffers = [[] for _ in range(num_envs)]
        self.current_language = [None] * num_envs

    def reset_env(self, env_idx: int):
        """Reset tracking for a specific environment."""
        self.timesteps[env_idx] = 0
        self.dones[env_idx] = False
        self.successes[env_idx] = False
        self.reset_counts[env_idx] += 1
        self.trials[env_idx] += 1                                      
        # Mark as inactive if max resets reached
        if self.reset_counts[env_idx] >= self.max_resets_per_env:
            self.active[env_idx] = False

    def reset_all(self):
        """Reset tracking for all environments."""
        self.timesteps[:] = 0
        self.dones[:] = False
        # Don't reset successes - they accumulate across all episodes
        # Don't reset reset_counts - they track total resets
        # Active status determined by reset_counts vs max_resets_per_env

    def deactivate_env(self, env_idx: int):
        """Mark an environment as inactive."""
        self.active[env_idx] = False

    def can_reset(self, env_idx: int) -> bool:
        """Check if an environment can still be reset."""
        return self.reset_counts[env_idx] < self.max_resets_per_env

    def get_active_indices(self) -> np.ndarray:
        """Get indices of active environments."""
        return np.where(self.active)[0]

    def num_active(self) -> int:
        """Get number of active environments."""
        return int(np.sum(self.active))

    def all_inactive(self) -> bool:
        """Check if all environments are inactive."""
        return not np.any(self.active)

    def all_max_resets_reached(self) -> bool:
        """Check if all environments have reached max resets."""
        return np.all(self.reset_counts >= self.max_resets_per_env)

    def start_new_episode(self, env_idx: int, language: str | None = None):
        self.frame_buffers[env_idx] = []
        self.current_language[env_idx] = language

    def record_frame(self, env_idx: int, frame: np.ndarray):
        if self.active[env_idx]:
            self.frame_buffers[env_idx].append(frame)

    def save_video(self, env_idx: int, success: bool, output_folder: str):
        frames = self.frame_buffers[env_idx]
        if len(frames) < 5:  # minimal length filter
            self.frame_buffers[env_idx] = []
            return

        lang = (self.current_language[env_idx] or "no-lang") \
            .replace(" ", "_").replace(":", "").replace(",", "").strip()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        status = "success" if success else "fail"
        filename = f"{ts}_{status}_{lang}.mp4"
        path = Path(output_folder) / filename

        try:
            h, w = frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(str(path), fourcc, 30.0, (w, h))

            for frame in frames:
                if frame.max() <= 1.0:
                    frame = (frame * 255).astype(np.uint8)
                if frame.shape[2] == 3:
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                writer.write(frame)

            writer.release()
            logging.info(f"Wrote video → {path}  ({len(frames)} frames)")
        except Exception as e:
            logging.error(f"Video write failed {filename}: {e}")

        self.frame_buffers[env_idx] = []


class MetaWorldServer(SocketServer):
    """ZMQ-based server for running MetaWorld simulation environments."""

    def __init__(
        self,
        benchmark_name: Literal["easy", "medium", "hard", "very_hard", "mt50"] = "easy",
        output_folder: str = "./videos",                           
        ip_address: str = "127.0.0.1",
        port: int = 5555,
        resolution: int = 480,
        max_workers: int = 4,
        compression_type: str = CompressionType.RAW.value,
        seed: int = 0,
        max_resets_per_env: int = 10,
    ):
        super().__init__(ip_address=ip_address, port=port, max_workers=max_workers)
        self.benchmark_name = benchmark_name.lower()
        self.output_folder = Path(output_folder)                   
        self.output_folder.mkdir(parents=True, exist_ok=True)      
        self.resolution = resolution
        self.compression_type = compression_type
        self.seed = seed
        self.max_resets_per_env = max_resets_per_env

        if self.benchmark_name not in BENCHMARK_CONFIG:
            raise ValueError(
                f"Invalid benchmark name '{benchmark_name}'. "
                f"Available: {list(BENCHMARK_CONFIG.keys())}"
            )

        self.config = BENCHMARK_CONFIG[self.benchmark_name]
        self.max_timesteps = self.config["max_steps"]

        self.vec_env: gym.vector.VectorEnv | None = None
        self.current_obs: dict | None = None
        self.episode_state: VectorizedEpisodeState | None = None

        self._init_benchmark()
        self._register_routes()

        logging.info(f"MetaWorldServer initialized on tcp://{ip_address}:{port}")
        logging.info(
            f"Benchmark: {benchmark_name}, "
            f"Resolution: {resolution}, Max resets per env: {max_resets_per_env}"
        )
        logging.info(f"Output → {self.output_folder}")

    def _register_routes(self) -> None:
        self.add_route(MetaWorldRoutes.GET_OBSERVATION.value, self.handle_request, blocking=True)
        self.add_route(MetaWorldRoutes.SEND_ACTION.value, self.handle_request, blocking=True)

    def _init_benchmark(self) -> None:
        benchmark_class = self.config["class"]
        benchmark_name_map = {
            "easy": "BenchmarkEasy",
            "medium": "BenchmarkMedium",
            "hard": "BenchmarkHard",
            "very_hard": "BenchmarkVeryHard",
            "mt50": "MT50"
        }

        logging.info(f"Creating vectorized environment for {self.benchmark_name}...")

        self.vec_env = gym.make_vec(
            f'Meta-World/{benchmark_name_map[self.benchmark_name]}',
            use_benchmark_wrapper=True,
            vector_strategy='sync',
            seed=self.seed,
            width=self.resolution,
            height=self.resolution
        )

        benchmark = benchmark_class(seed=self.seed)
        env_names = list(benchmark.train_classes.keys())
        self.num_envs = len(env_names)

        self.episode_state = VectorizedEpisodeState(
            num_envs=self.num_envs,
            max_timesteps=self.max_timesteps,
            max_resets_per_env=self.max_resets_per_env,
            env_names=env_names,
        )

        logging.info(f"Loaded benchmark with {self.num_envs} environments: {env_names}")

        self._reset_all_envs()

    def _reset_all_envs(self) -> dict:
        if self.vec_env is None:
            raise RuntimeError("Vectorized environment not initialized.")

        obs, _ = self.vec_env.reset(seed=self.seed)
        self.current_obs = obs
        self.episode_state.reset_all()

        langs = obs.get("language_instruction", [None] * self.num_envs)
        for i in range(self.num_envs):
            self.episode_state.start_new_episode(i, langs[i])

        logging.info("Reset all environments")
        return obs

    def _step_env(self, actions: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, dict]:
        if self.vec_env is None:
            raise RuntimeError("Environment not initialized. Call reset first.")

        obs, rewards, terminateds, truncateds, infos = self.vec_env.step(actions)
        self.current_obs = obs

        pixels = obs.get("pixels")
        if pixels is not None:
            active = self.episode_state.get_active_indices()
            for i in active:
                self.episode_state.record_frame(i, pixels[i])

        return obs, rewards, terminateds, truncateds, infos

    def _build_observation_response(
        self, obs: dict, request_data: dict
    ) -> dict[str, Any]:
        active_indices = self.episode_state.get_active_indices()
        num_active = len(active_indices)

        response: dict[str, Any] = {
            MetaWorldResponseKeys.STATUS.value: MetaWorldStatus.FINISHED.value if num_active == 0 else MetaWorldStatus.WAITING_ACTION.value,
            MetaWorldResponseKeys.COMPRESSION_TYPE.value: self.compression_type,
            MetaWorldResponseKeys.IMAGE_HEIGHT.value: int(self.resolution),
            MetaWorldResponseKeys.IMAGE_WIDTH.value: int(self.resolution),
            MetaWorldResponseKeys.ACTIVE_ENV_INDICES.value: active_indices.tolist(),
        }

        if request_data.get(MetaWorldRequestKeys.REQUEST_IMAGE.value, True):
            pixels = obs.get("pixels", None)
            if pixels is not None:
                compressed_images = []
                for i in active_indices:
                    img = pixels[i]
                    if img.dtype != np.uint8:
                        img = (img * 255).astype(np.uint8)
                    compressed_images.append(
                        compress_array(img, method=self.compression_type, as_base64=True)
                    )
                response[MetaWorldResponseKeys.IMAGE.value] = compressed_images

        if request_data.get(MetaWorldRequestKeys.REQUEST_AGENT_POS.value, True):
            agent_pos = obs.get("agent_pos", None)
            if agent_pos is not None:
                response[MetaWorldResponseKeys.AGENT_POS.value] = agent_pos[active_indices].tolist()

        if request_data.get(MetaWorldRequestKeys.REQUEST_LANGUAGE_INSTRUCTION.value, True):
            language_instructions = obs.get("language_instruction", None)
            if language_instructions is not None:
                response[MetaWorldResponseKeys.LANGUAGE_INSTRUCTION.value] = [
                    language_instructions[i] for i in active_indices
                ]

        return response

    def _handle_get_observation(self, request_data: dict) -> tuple[bool, dict]:
        if self.current_obs is None:
            return False, {
                MetaWorldResponseKeys.ERROR_MSG.value: "No observation available. Reset environments first."
            }
        response = self._build_observation_response(self.current_obs, request_data)
        return True, response

    def _handle_send_action(self, request_data: dict) -> tuple[bool, dict]:
        actions = request_data.get(MetaWorldRequestKeys.ROBOT_ACTIONS.value, None)
        if actions is None:
            return False, {
                MetaWorldResponseKeys.ERROR_MSG.value: "Missing 'robot_actions' in request"
            }

        actions = np.array(actions)
        active_indices = self.episode_state.get_active_indices()
        num_active = len(active_indices)

        if num_active == 0:
            return False, {
                MetaWorldResponseKeys.STATUS.value: MetaWorldStatus.FINISHED.value,
                MetaWorldResponseKeys.ERROR_MSG.value: "All environments are inactive",
            }

        if actions.shape[0] != num_active:
            return False, {
                MetaWorldResponseKeys.ERROR_MSG.value: (
                    f"Expected {num_active} actions (for active envs), got {actions.shape[0]}"
                )
            }

        full_actions = np.zeros((self.num_envs, actions.shape[1]), dtype=actions.dtype)
        full_actions[active_indices] = actions

        obs, rewards, terminateds, truncateds, infos = self._step_env(full_actions)

        self.episode_state.timesteps[active_indices] += 1

        environments_reset = []

        for env_idx in active_indices:
            done = terminateds[env_idx] or truncateds[env_idx]

            if done:
                environments_reset.append(int(env_idx))

                success = False
                if "final_info" in infos and env_idx < len(infos["final_info"]):
                    success = infos['final_info']['success'][env_idx]
                    if success:
                        self.episode_state.successes[env_idx] += 1

                self.episode_state.save_video(
                    env_idx, success, str(self.output_folder)
                )

                self.episode_state.reset_counts[env_idx] += 1

                if not self.episode_state.can_reset(env_idx):
                    self.episode_state.deactivate_env(env_idx)
                    logging.info(
                        f"Environment {env_idx} ({self.episode_state.env_names[env_idx]}) "
                        f"reached max resets. "
                        f"Successes: {self.episode_state.successes[env_idx]}/{self.max_resets_per_env}"
                    )
                else:
                    self.episode_state.timesteps[env_idx] = 0
                    self.episode_state.dones[env_idx] = False
                    new_lang = obs.get("language_instruction", [None] * self.num_envs)[env_idx]
                    self.episode_state.start_new_episode(env_idx, new_lang)

        response = self._build_observation_response(self.current_obs, request_data)
        response[MetaWorldResponseKeys.RESET_ENV_IDX.value] = environments_reset

        if self.episode_state.all_inactive():
            response[MetaWorldResponseKeys.STATUS.value] = MetaWorldStatus.FINISHED.value
            logging.info("All environments have completed max resets.")
            self._save_final_csv()

        return True, response

    def _save_final_csv(self):
        total_success = 0
        total_trials = 0
        lines = ["task,success_rate"]

        for i in range(self.num_envs):
            s = self.episode_state.successes[i]
            t = self.episode_state.trials[i]
            rate = s / t if t > 0 else 0.0
            lines.append(f"{self.episode_state.env_names[i]},{rate:.4f}")
            total_success += s
            total_trials += t

        overall = total_success / total_trials if total_trials > 0 else 0.0
        lines.append(f"total,{overall:.4f}")

        path = self.output_folder / "results.csv"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        logging.info(f"Results saved → {path}")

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
        return route, self.episode_state.dones.copy(), self.episode_state.successes.copy()

    def shutdown(self) -> None:
        logging.info("Shutting down MetaWorldServer...")
        if self.vec_env is not None:
            self.vec_env.close()
        self.executor.shutdown(wait=False)
        logging.info("MetaWorldServer shut down complete.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MetaWorld Policy Server")
    parser.add_argument("--benchmark", type=str, default="easy",
                        choices=["easy", "medium", "hard", "very_hard", "mt50"])
    parser.add_argument("--output-folder", type=str, default="./videos")  
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--resolution", type=int, default=480)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-resets", type=int, default=100)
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
        max_resets_per_env=args.max_resets,
        compression_type=args.compression,
    )

    try:
        logging.info("Server ready. Waiting for client connections...")
        while True:
            route, dones, successes = server.handle_client_request()
            if server.episode_state.all_max_resets_reached():
                logging.info("All environments have reached max resets. Shutting down.")
                break
    except KeyboardInterrupt:
        logging.info("Interrupted by user")
    finally:
        server.shutdown()