"""Vectorized MetaWorld environment manager for benchmark evaluation."""

import csv
import datetime
import logging
from pathlib import Path

import gymnasium as gym
import numpy as np
from metaworld.env_dict import (
    BENCHMARK_EASY_V3,
    BENCHMARK_HARD_V3,
    BENCHMARK_MEDIUM_V3,
    BENCHMARK_VERY_HARD_V3,
    TASK_DESCRIPTIONS,
)

from versatil_inference.episode_recorder import EpisodeRecorder
from tso_robotics_sockets import InferenceResponseKey, ServerStatus
from versatil_constants.metaworld import MetaWorldCamera, MetaWorldProprioKey
from versatil_constants.shared import ObsKey

from versatil_inference.constants import (
    DEFAULT_CLIENT_NAME,
    METAWORLD_GYM_ENVIRONMENT_ID,
    BenchmarkName,
    MetaWorldGymKey,
    MetaWorldTrajectoryColumn,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


class Environment:
    """Manages vectorized MetaWorld environments for benchmark evaluation.

    Tasks are processed in batches of max_parallel_envs. Only one batch's
    vectorized environment is alive at a time. When all tasks in the current
    batch finish, the vectorized environment is closed and the next batch
    is created.
    """

    def __init__(
        self,
        benchmark_id: str,
        seed: int,
        resolution: int,
        num_trials_per_task: int,
        output_folder: str,
        max_parallel_envs: int = 10,
        vector_strategy: str = "sync",
        environments_list: list[str] | None = None,
        start_task_index: int = 0,
        prior_successes: int = 0,
        prior_episodes: int = 0,
    ):
        self.environments_list = environments_list or []
        self.current_status = ServerStatus.CREATING_ENV.value
        self.seed = seed
        self.benchmark_id = benchmark_id
        self.num_trials_per_task = num_trials_per_task
        self.output_folder = output_folder
        self.vector_strategy = vector_strategy
        self.resolution = resolution
        self.max_parallel_envs = max_parallel_envs
        self.start_task_index = start_task_index
        self.prior_successes = prior_successes
        self.prior_episodes = prior_episodes
        self.vectorized_environment = None
        self.client_name = DEFAULT_CLIENT_NAME
        self.recently_reset_indices: list[int] = []
        self.number_of_environments = len(self.environments_list)
        self.active_environments = [False] * self.number_of_environments
        self.steps_counts = [0] * self.number_of_environments
        self.number_of_resets = [0] * self.number_of_environments
        self.environments_successes = [0] * self.number_of_environments
        self.recorders: list[EpisodeRecorder | None] = (
            [None] * self.number_of_environments
        )
        self.trajectory_columns = [
            column.value for column in MetaWorldTrajectoryColumn
        ]
        self._batch_global_indices: list[int] = []
        self.latest_observation: dict[int, dict] | None = None
        self._rollout_date = datetime.datetime.now().strftime(
            "%Y-%m-%d_%H-%M-%S"
        )
        logging.info(
            f"Creating environment for {self.number_of_environments} tasks "
            f"(max {self.max_parallel_envs} parallel)"
        )

    @property
    def rollout_directory(self) -> Path:
        """Build the structured rollout output path.

        If output_folder is set:
            {output_folder}/{safe_client_name}/{benchmark_id}/{date}/
        Default:
            {client_checkpoint_dir}/rollouts/{checkpoint_name}/{benchmark_id}/{date}/

        Returns:
            Rollout output directory path.
        """
        client_path = Path(self.client_name)
        if self.output_folder:
            safe_client_name = self.client_name.strip("/").replace(
                "/", "_"
            )
            return (
                Path(self.output_folder)
                / safe_client_name
                / self.benchmark_id
                / self._rollout_date
            )
        return (
            client_path.parent
            / "rollouts"
            / client_path.name
            / self.benchmark_id
            / self._rollout_date
        )

    def initialize(self) -> None:
        """Create the first batch of environments and perform initial setup.

        When start_task_index > 0, skips earlier tasks to resume evaluation.
        Intended to run in a background thread. Sets status to WAITING_ACTION
        when complete.
        """
        for i in range(self.start_task_index):
            self.active_environments[i] = False
        end = min(
            self.start_task_index + self.max_parallel_envs,
            self.number_of_environments,
        )
        self._batch_global_indices = list(range(self.start_task_index, end))
        if self.start_task_index > 0:
            logging.info(
                f"Resuming from task {self.start_task_index} "
                f"(prior: {self.prior_successes}/{self.prior_episodes})"
            )
        self._create_batch_vectorized_environment()
        self.current_status = ServerStatus.WAITING_ACTION.value

    def _create_batch_vectorized_environment(self) -> None:
        """Create a vectorized gymnasium environment for the current batch."""
        batch_environments = [
            self.environments_list[global_index]
            for global_index in self._batch_global_indices
        ]
        batch_size = len(batch_environments)
        logging.info(
            f"Creating batch: tasks {self._batch_global_indices[0]}-"
            f"{self._batch_global_indices[-1]} "
            f"({batch_size} parallel envs)"
        )
        self.vectorized_environment = gym.make_vec(
            METAWORLD_GYM_ENVIRONMENT_ID,
            envs_list=batch_environments,
            use_benchmark_wrapper=True,
            vector_strategy=self.vector_strategy,
            seed=self.seed,
            width=self.resolution,
            height=self.resolution,
        )
        for global_index in self._batch_global_indices:
            self.active_environments[global_index] = True
            self.steps_counts[global_index] = 0
            self.recorders[global_index] = EpisodeRecorder(
                environment_id=self.benchmark_id,
                language_instruction=TASK_DESCRIPTIONS[
                    self.environments_list[global_index]
                ],
                trajectory_columns=self.trajectory_columns,
            )
        observation, _ = self.vectorized_environment.reset(seed=self.seed)
        rollout_directory = self.rollout_directory
        for local_index in range(batch_size):
            global_index = self._batch_global_indices[local_index]
            self.recorders[global_index].add_observation(
                frame=observation[MetaWorldGymKey.AGENT_VIEW.value][
                    local_index
                ],
                trajectory_row=self._build_trajectory_row(
                    observation=observation, local_index=local_index
                ),
                reward=0.0,
                output_directory=rollout_directory,
            )
        self.latest_observation = self._unbatch_observation(observation)
        self.recently_reset_indices = list(range(batch_size))

    def _advance_to_next_batch(self) -> bool:
        """Close current vectorized environment and create the next batch.

        Returns:
            True if a new batch was created, False if all tasks are done.
        """
        self.vectorized_environment.close()
        self.vectorized_environment = None
        next_start = self._batch_global_indices[-1] + 1
        if next_start >= self.number_of_environments:
            return False
        end = min(
            next_start + self.max_parallel_envs,
            self.number_of_environments,
        )
        self._batch_global_indices = list(range(next_start, end))
        self._create_batch_vectorized_environment()
        return True

    def _unbatch_observation(self, observation: dict) -> dict[int, dict]:
        """Convert vectorized observation into per-environment dicts.

        Args:
            observation: Raw vectorized gym observation.

        Returns:
            Dict mapping batch-local env index to observation dict.
        """
        active_local_indices = self._get_active_local_indices()
        result = {}
        for local_index in active_local_indices:
            global_index = self._batch_global_indices[local_index]
            result[local_index] = {
                MetaWorldCamera.AGENTVIEW.value: (
                    observation[MetaWorldGymKey.AGENT_VIEW.value][local_index]
                    if MetaWorldGymKey.AGENT_VIEW.value in observation
                    else None
                ),
                MetaWorldProprioKey.EE_POS_ACTION.value: (
                    observation[MetaWorldGymKey.AGENT_POS.value][local_index]
                    if MetaWorldGymKey.AGENT_POS.value in observation
                    else None
                ),
                MetaWorldProprioKey.GRIPPER_STATE_ACTION.value: (
                    observation[MetaWorldGymKey.AGENT_GRIPPER.value][
                        local_index
                    ]
                    if MetaWorldGymKey.AGENT_GRIPPER.value in observation
                    else None
                ),
                ObsKey.LANGUAGE.value: (
                    TASK_DESCRIPTIONS[self.environments_list[global_index]]
                ),
            }
        return result

    def _build_trajectory_row(
        self, observation: dict, local_index: int
    ) -> dict[str, float]:
        """Build a trajectory row dict from a vectorized observation.

        Args:
            observation: Raw vectorized gym observation.
            local_index: Batch-local index of the environment.

        Returns:
            Dict mapping trajectory column names to float values.
        """
        end_effector_position = observation[MetaWorldGymKey.AGENT_POS.value][
            local_index
        ]
        gripper = observation[MetaWorldGymKey.AGENT_GRIPPER.value][
            local_index
        ]
        return {
            MetaWorldTrajectoryColumn.EE_POS_X.value: float(
                end_effector_position[0]
            ),
            MetaWorldTrajectoryColumn.EE_POS_Y.value: float(
                end_effector_position[1]
            ),
            MetaWorldTrajectoryColumn.EE_POS_Z.value: float(
                end_effector_position[2]
            ),
            MetaWorldTrajectoryColumn.GRIPPER.value: float(gripper[0]),
        }

    def _build_single_trajectory_row(
        self, observation: dict
    ) -> dict[str, float]:
        """Build a trajectory row from one unbatched observation."""
        end_effector_position = observation[
            MetaWorldGymKey.AGENT_POS.value
        ]
        gripper = observation[MetaWorldGymKey.AGENT_GRIPPER.value]
        return {
            MetaWorldTrajectoryColumn.EE_POS_X.value: float(
                end_effector_position[0]
            ),
            MetaWorldTrajectoryColumn.EE_POS_Y.value: float(
                end_effector_position[1]
            ),
            MetaWorldTrajectoryColumn.EE_POS_Z.value: float(
                end_effector_position[2]
            ),
            MetaWorldTrajectoryColumn.GRIPPER.value: float(gripper[0]),
        }

    def _get_active_local_indices(self) -> list[int]:
        """Return batch-local indices of active environments."""
        return [
            local_index
            for local_index, global_index
            in enumerate(self._batch_global_indices)
            if self.active_environments[global_index]
        ]

    def get_latest_observation(self) -> dict[int, dict]:
        """Return latest observation with timestep added for each environment."""
        if self.latest_observation is None:
            return {}
        latest_observation = self.latest_observation.copy()
        for local_index in list(latest_observation.keys()):
            global_index = self._batch_global_indices[local_index]
            latest_observation[local_index][
                InferenceResponseKey.TIMESTEP.value
            ] = self.steps_counts[global_index]
        return latest_observation

    def consume_reset_indices(self) -> list[int]:
        """Return and clear the list of recently reset environment indices."""
        indices = self.recently_reset_indices
        self.recently_reset_indices = []
        return indices

    def step(self, actions: dict[int, np.ndarray]) -> dict[int, dict]:
        """Step all batch environments with given actions.

        Args:
            actions: Mapping from batch-local index to action array.

        Returns:
            Per-environment observation dicts with timestep info.
        """
        if self.current_status == ServerStatus.FINISHED.value:
            return {}

        batch_size = len(self._batch_global_indices)
        all_environment_actions = []
        for local_index in range(batch_size):
            global_index = self._batch_global_indices[local_index]
            if not self.active_environments[global_index]:
                all_environment_actions.append(np.zeros(4))
            else:
                action = actions.get(local_index, np.zeros(4))
                all_environment_actions.append(action)
        all_environment_actions = np.array(all_environment_actions)
        observation, rewards, terminateds, truncateds, information = (
            self.vectorized_environment.step(all_environment_actions)
        )
        self.recently_reset_indices = []
        active_local_indices = self._get_active_local_indices()
        rollout_directory = self.rollout_directory
        for local_index in active_local_indices:
            global_index = self._batch_global_indices[local_index]
            done = (
                terminateds[local_index] or truncateds[local_index]
            )
            if done:
                self.steps_counts[global_index] = 0
                self.number_of_resets[global_index] += 1
                success = False
                if MetaWorldGymKey.FINAL_INFO.value in information:
                    success = information[
                        MetaWorldGymKey.FINAL_INFO.value
                    ][MetaWorldGymKey.SUCCESS.value][local_index]
                    self.environments_successes[global_index] += int(
                        success
                    )
                final_observations = information.get(
                    MetaWorldGymKey.FINAL_OBSERVATION.value
                )
                if final_observations is not None:
                    # Gymnasium >=1.0 stores final observations as an object
                    # array containing one unbatched dict per environment.
                    # Older versions exposed a dict of batched arrays.
                    if isinstance(final_observations, dict):
                        final_frame = final_observations[
                            MetaWorldGymKey.AGENT_VIEW.value
                        ][local_index]
                        final_trajectory_row = (
                            self._build_trajectory_row(
                                observation=final_observations,
                                local_index=local_index,
                            )
                        )
                    else:
                        final_observation = final_observations[local_index]
                        final_frame = final_observation[
                            MetaWorldGymKey.AGENT_VIEW.value
                        ]
                        final_trajectory_row = (
                            self._build_single_trajectory_row(
                                observation=final_observation
                            )
                        )
                    self.recorders[global_index].add_observation(
                        frame=final_frame,
                        trajectory_row=final_trajectory_row,
                        reward=rewards[local_index],
                        output_directory=rollout_directory,
                    )
                self.recorders[global_index].save(
                    was_success=success,
                    output_directory=rollout_directory,
                )
                logging.info(
                    f"Task {global_index} "
                    f"({self.environments_list[global_index]}): "
                    f"episode done, success={success}, "
                    f"trials={self.number_of_resets[global_index]}"
                    f"/{self.num_trials_per_task}"
                )
                if (
                    self.number_of_resets[global_index]
                    >= self.num_trials_per_task
                ):
                    self.active_environments[global_index] = False
                    self.recorders[global_index] = None
                else:
                    self.recently_reset_indices.append(local_index)
                    self.recorders[global_index].reset()
                    self.recorders[global_index].add_observation(
                        frame=observation[
                            MetaWorldGymKey.AGENT_VIEW.value
                        ][local_index],
                        trajectory_row=self._build_trajectory_row(
                            observation=observation,
                            local_index=local_index,
                        ),
                        reward=0.0,
                        output_directory=rollout_directory,
                    )
            else:
                self.steps_counts[global_index] += 1
                self.recorders[global_index].add_observation(
                    frame=observation[MetaWorldGymKey.AGENT_VIEW.value][
                        local_index
                    ],
                    trajectory_row=self._build_trajectory_row(
                        observation=observation,
                        local_index=local_index,
                    ),
                    reward=rewards[local_index],
                    output_directory=rollout_directory,
                )
        self.latest_observation = self._unbatch_observation(observation)
        batch_active = any(
            self.active_environments[global_index]
            for global_index in self._batch_global_indices
        )
        if batch_active:
            self.current_status = ServerStatus.WAITING_ACTION.value
        else:
            has_more = self._advance_to_next_batch()
            if has_more:
                self.current_status = ServerStatus.WAITING_ACTION.value
            else:
                self._write_results_csv()
                self.current_status = ServerStatus.FINISHED.value
        return self.get_latest_observation()

    def _write_results_csv(self) -> None:
        """Write per-environment and per-benchmark success rates to CSV."""
        benchmarks = {
            BenchmarkName.EASY.value: set(BENCHMARK_EASY_V3.keys()),
            BenchmarkName.MEDIUM.value: set(BENCHMARK_MEDIUM_V3.keys()),
            BenchmarkName.HARD.value: set(BENCHMARK_HARD_V3.keys()),
            BenchmarkName.VERY_HARD.value: set(
                BENCHMARK_VERY_HARD_V3.keys()
            ),
        }
        output_directory = self.rollout_directory
        output_directory.mkdir(parents=True, exist_ok=True)
        csv_path = output_directory / "results.csv"
        start = self.start_task_index
        environment_data = []
        for index, environment_name in enumerate(self.environments_list):
            successes = self.environments_successes[index]
            trials = self.number_of_resets[index]
            success_rate = successes / trials if trials > 0 else 0.0
            environment_data.append(
                (environment_name, successes, trials, success_rate)
            )
        benchmark_results = {}
        for benchmark_name, benchmark_environments in benchmarks.items():
            matching = [
                (name, successes, trials, success_rate)
                for name, successes, trials, success_rate in environment_data
                if name in benchmark_environments
            ]
            if matching:
                total_successes = sum(
                    successes for _, successes, _, _ in matching
                )
                total_trials = sum(trials for _, _, trials, _ in matching)
                mean_success_rate = sum(
                    success_rate for _, _, _, success_rate in matching
                ) / len(matching)
                benchmark_results[benchmark_name] = (
                    total_successes,
                    total_trials,
                    mean_success_rate,
                )
        total_successes = sum(
            successes for _, successes, _, _ in environment_data
        )
        total_trials = sum(trials for _, _, trials, _ in environment_data)
        overall_success_rate = (
            sum(
                success_rate
                for _, _, _, success_rate in environment_data
            )
            / len(environment_data)
            if environment_data
            else 0.0
        )
        with open(csv_path, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    "environment_name",
                    "num_success/num_trials",
                    "success_rate",
                ]
            )
            for name, successes, trials, success_rate in environment_data:
                writer.writerow(
                    [name, f"{successes}/{trials}", f"{success_rate:.4f}"]
                )
            if benchmark_results:
                writer.writerow([])
                for benchmark_name, (
                    benchmark_successes,
                    benchmark_trials,
                    benchmark_success_rate,
                ) in benchmark_results.items():
                    writer.writerow(
                        [
                            benchmark_name,
                            f"{benchmark_successes}/{benchmark_trials}",
                            f"{benchmark_success_rate:.4f}",
                        ]
                    )
            writer.writerow([])
            combined_successes = total_successes + self.prior_successes
            combined_episodes = total_trials + self.prior_episodes
            combined_rate = (
                combined_successes / combined_episodes
                if combined_episodes > 0
                else 0.0
            )
            writer.writerow(
                [
                    "overall",
                    f"{combined_successes}/{combined_episodes}",
                    f"{combined_rate:.4f}",
                ]
            )
            if self.prior_episodes > 0:
                writer.writerow(
                    [
                        "prior (from resumed run)",
                        f"{self.prior_successes}/{self.prior_episodes}",
                        "",
                    ]
                )
        logging.info(f"Results saved to {csv_path}")

    def close(self) -> None:
        """Close the vectorized gymnasium environment."""
        if self.vectorized_environment is not None:
            self.vectorized_environment.close()
            self.vectorized_environment = None
