"""Runs MetaWorld evaluation via ZMQ communication with a policy client."""

import datetime
import logging
import os
from dataclasses import dataclass
from typing import Optional

import draccus
import wandb

from tso_robotics_sockets import ServerStatus, TransportKey

from versatil_inference.server import MetaWorldServer
from versatil_inference.constants import BenchmarkName

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

DATE_TIME = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


@dataclass
class EvalConfig:
    """Configuration for MetaWorld evaluation."""
    task_suite_name: str = BenchmarkName.MT50.value
    seed: int = 0
    resolution: int = 480
    num_trials_per_task: int = 10
    output_folder: str = ""
    environments_list: Optional[list[str]] = None
    ip_address: str = "0.0.0.0"
    port: int = 5555
    compression_type: str = "raw"
    run_id_note: Optional[str] = None
    local_log_dir: str = "./experiments/logs"
    use_wandb: bool = False
    wandb_project: str = "metaworld-eval"
    wandb_entity: str = ""
    max_parallel_envs: int = 10
    start_task_index: int = 0
    prior_successes: int = 0
    prior_episodes: int = 0


def run_evaluation(config: EvalConfig) -> None:
    """Create the server and run the evaluation loop.

    Args:
        config: Evaluation configuration.
    """
    run_id = f"EVAL-metaworld-{config.task_suite_name}-{DATE_TIME}"
    if config.run_id_note:
        run_id += f"--{config.run_id_note}"
    os.makedirs(config.local_log_dir, exist_ok=True)
    log_filepath = os.path.join(config.local_log_dir, run_id + ".txt")
    if config.use_wandb:
        wandb.init(
            entity=config.wandb_entity,
            project=config.wandb_project,
            name=run_id,
        )
    server = MetaWorldServer(
        ip_address=config.ip_address,
        port=config.port,
        compression_type=config.compression_type,
        benchmark_name=config.task_suite_name,
        seed=config.seed,
        resolution=config.resolution,
        num_trials_per_task=config.num_trials_per_task,
        output_folder=config.output_folder,
        environments_list=config.environments_list,
        max_parallel_envs=config.max_parallel_envs,
        start_task_index=config.start_task_index,
        prior_successes=config.prior_successes,
        prior_episodes=config.prior_episodes,
    )
    logging.info(
        f"Benchmark: {config.task_suite_name}, "
        f"Waiting for client on tcp://{config.ip_address}:{config.port}"
    )

    try:
        while True:
            response = server.handle_client_request()
            if (
                response.get(TransportKey.STATUS.value)
                == ServerStatus.FINISHED.value
            ):
                break
    except KeyboardInterrupt:
        logging.info("Interrupted by user")
    finally:
        server.shutdown()

    rollout_directory = server.environment.rollout_directory
    rollout_directory.mkdir(parents=True, exist_ok=True)
    log_filepath = str(rollout_directory / "log.txt")
    _log_results(server=server, config=config, log_filepath=log_filepath)
    logging.info(f"Log saved to: {log_filepath}")


def _log_results(
    server: MetaWorldServer,
    config: EvalConfig,
    log_filepath: str,
) -> None:
    """Write per-task and overall results to local log file and wandb.

    Args:
        server: Server containing the evaluated environment.
        config: Evaluation configuration.
        log_filepath: Path for the local log file.
    """
    environment = server.environment
    if config.use_wandb:
        wandb.config.update({
            "client_name": environment.client_name,
            "benchmark_name": config.task_suite_name,
        })
    total_successes = 0
    total_trials = 0
    with open(log_filepath, "w") as log_file:
        log_file.write(f"Benchmark: {config.task_suite_name}\n\n")
        for index, environment_name in enumerate(
            environment.environments_list
        ):
            successes = environment.environments_successes[index]
            trials = environment.number_of_resets[index]
            task_rate = successes / trials if trials > 0 else 0.0
            total_successes += successes
            total_trials += trials
            log_file.write(
                f"{environment_name}: "
                f"{successes}/{trials} ({task_rate:.4f})\n"
            )
            if config.use_wandb:
                wandb.log(
                    {
                        f"success_rate/{environment_name}": task_rate,
                        f"num_episodes/{environment_name}": trials,
                    }
                )
        overall_rate = (
            total_successes / total_trials if total_trials > 0 else 0.0
        )
        combined_successes = total_successes + config.prior_successes
        combined_episodes = total_trials + config.prior_episodes
        combined_rate = (
            combined_successes / combined_episodes
            if combined_episodes > 0
            else 0.0
        )
        log_file.write(
            f"\nTotal: {combined_successes}/{combined_episodes}\n"
        )
        log_file.write(f"Overall success rate: {combined_rate:.4f}\n")
        if config.prior_episodes > 0:
            log_file.write(
                f"(includes prior: {config.prior_successes}/{config.prior_episodes})\n"
            )
    if config.use_wandb:
        wandb.log(
            {
                "success_rate/total": combined_rate,
                "num_episodes/total": combined_episodes,
            }
        )
    logging.info(
        f"Final success rate: {combined_rate * 100:.1f}% "
        f"({combined_successes}/{combined_episodes})"
    )


@draccus.wrap()
def eval_metaworld(config: EvalConfig) -> None:
    """Entry point for MetaWorld evaluation."""
    run_evaluation(config=config)


if __name__ == "__main__":
    eval_metaworld()