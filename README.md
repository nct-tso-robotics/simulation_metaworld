# Meta-World+ with Socket Server Integration

> Fork of [Meta-World+](https://github.com/Farama-Foundation/Metaworld) (McLean et al., 2025).

This repository integrates the **Meta-World+** simulation framework with a ZMQ-based Socket Server that enables remote policy evaluation. The server can be used together with a Policy Client from the VersatIL library, allowing the policy learning library to remain independent of the simulation engine.

## License and Credits

This repository is distributed under the MIT license inherited from
Meta-World. It is a VersatIL socket-server integration fork of
[Meta-World+](https://github.com/Farama-Foundation/Metaworld). Assets and
benchmark code retain their upstream terms and citation requirements.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           Machine A (GPU Server)                            │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                     VersatIL Policy Client                            │  │
│  │  - Loads trained checkpoint                                           │  │
│  │  - Receives observations via ZMQ                                      │  │
│  │  - Computes actions using the policy                                  │  │
│  │  - Sends actions back to simulation server                            │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                              ZMQ Socket
                           (TCP connection)
                                    │
┌─────────────────────────────────────────────────────────────────────────────┐
│                        Machine B (Simulation Server)                        │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                   Meta-World+ Policy Server                           │  │
│  │  - Runs Meta-World+ simulation environment                            │  │
│  │  - Handles environment resets and stepping                            │  │
│  │  - Sends observations (images, proprioception)                        │  │
│  │  - Receives and executes actions                                      │  │
│  │  - Tracks episode success/failure                                     │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Installation

### Prerequisites

- Python 3.10+
- Mamba (for environment management)

### Setup Steps

1. **Create a mamba environment and install dependencies:**
   ```bash
   mamba create -n metaworld python=3.11
   mamba activate metaworld
   ```

2. **Clone and install:**
   ```bash
   git clone https://github.com/nct-tso-robotics/simulation_metaworld.git
   cd metaworldplus
   pip install -e .
   ```

### Communication Dependencies

This project uses [tso-robotics-sockets](https://github.com/Lorenzo-Mazza/tso_robotics_sockets) for ZMQ socket communication and [versatil-constants](https://github.com/Lorenzo-Mazza/versatil_constants) for shared domain constants. Both are installed automatically via `pyproject.toml`.

## API

The Meta-World API follows the [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) API for environment creation and environment interactions.

To create a benchmark and interact with it:

```python
import gymnasium as gym
import metaworld


env = gym.make("Meta-World/MT1", env_name="reach-v3")

observation, info = env.reset()
for _ in range(500):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)

env.close()
```

## Available Benchmarks

### Multi-Task Benchmarks
The MT1, MT10, and MT50 benchmarks are the Multi-Task Benchmarks. These benchmarks are used to learn a multi-task policy that can learn 1, 10, or 50 training tasks simultaneously. MT1 benchmarks can be created with any of the 50 tasks available in Meta-World.
In the MT10 and MT50 benchmarks, the observations returned by the benchmark will come with one-hot task IDs appended to the state.

### Meta-Learning Benchmarks
The ML1, ML10, and ML45 benchmarks are 3 meta-reinforcement learning benchmarks available in Meta-World. The ML1 benchmark can be used with any of the 50 tasks available in Meta-World.
The ML1 benchmark tests for few-shot adaptation to goal variations within a single task. The ML10 and ML45 both test few-shot adaptation to new tasks. ML10 comprises 10 train tasks with 5 test tasks, while ML45 comprises of 45 training tasks with 5 test tasks.


## Creating Multi-Task Benchmarks

### MT1
```python
import gymnasium as gym
import metaworld

seed = 42 # for reproducibility

env = gym.make('Meta-World/MT1', env_name='reach-v3', seed=seed) # MT1 with the reach environment

obs, info = env.reset()

a = env.action_space.sample() # randomly sample an action
obs, reward, truncate, terminate, info = env.step(a) # apply the randomly sampled action
```

### MT10
MT10 has two different versions that can be returned by ```gym.make```. The first version is the synchronous version of the benchmark where all environments are contained within the same process.
For users with limited compute resources, the synchronous option needs the least resources.
```python
import gymnasium as gym
import metaworld

seed = 42

envs = gym.make_vec('Meta-World/MT10', vector_strategy='sync', seed=seed) # this returns a Synchronous Vector Environment with 10 environments

obs, info = envs.reset() # reset all 10 environments

a = env.action_space.sample() # sample an action for each environment

obs, reward, truncate, terminate, info = envs.step(a) # step all 10 environments
```
Alternatively, for users with more compute we also provide the asynchronous version of the MT10 benchmark where each environment is isolated in it's own process and must use inter-process messaging via pipes to communicate.

```python
envs = gym.make_vec('Meta-World/MT10', vector_strategy='async', seed=seed) # this returns an Asynchronous Vector Environment with 10 environments
```

### MT50
MT50 also contains two different versions, a synchronous and an asynchronous version, of the environments.
```python
import gymnasium as gym
import metaworld

seed = 42

envs = gym.make_vec('Meta-World/MT50', vector_strategy='sync', seed=seed) # this returns a Synchronous Vector Environment with 50 environments

obs, info = envs.reset() # reset all 50 environments

a = env.action_space.sample() # sample an action for each environment

obs, reward, truncate, terminate, info = envs.step(a) # step all 50 environments
```

```python
envs = gym.make_vec('Meta-World/MT50', vector_strategy='async', seed=seed) # this returns an Asynchronous Vector Environment with 50 environments
```


## Meta-Learning Benchmarks
Each Meta-reinforcement learning benchmark has training and testing environments. These environments must be created separately as follows.

### ML1
```python
import gymnasium as gym
import metaworld

seed = 42


train_envs = gym.make('Meta-World/ML1-train', env_name='reach-V3', seed=seed)
test_envs = gym.make('Meta-World/ML1-test', env_name='reach-V3', seed=seed)

# training procedure use train_envs
# testing procedure use test_envs

```


### ML10
Similar to the Multi-Task benchmarks, the ML10 and ML45 environments can be run in synchronous or asynchronous modes.


```python
import gymnasium as gym
import metaworld

train_envs = gym.make_vec('Meta-World/ML10-train', vector_strategy='sync', seed=seed) # or vector_strategy='async'
test_envs = gym.make_vec('Meta-World/ML10-test', vector_strategy='sync', seed=seed) # or vector_strategy='async'
```


### ML45
```python
import gymnasium as gym
import metaworld

train_envs = gym.make_vec('Meta-World/ML45-train', vector_strategy='sync', seed=seed) # or vector_strategy='async'
test_envs = gym.make_vec('Meta-World/ML45-test', vector_strategy='sync', seed=seed) # or vector_strategy='async'
```


## Custom Benchmarks
Finally, we also provide support for creating custom benchmarks by combining any number of Meta-World environments.

The prefix 'mt' will return environments that are goal observable for Multi-Task reinforcement learning, while the prefix 'ml' will return environments that are partially observable for Meta-reinforcement learning.
Like the included MT and ML benchmarks, these environments can also be run in synchronous or asynchronous mode.
In order to create a custom benchmark, the user must provide a list of environment names with the suffix '-v3'.

```python
import gymnasium as gym
import metaworld

envs = gym.make_vec('Meta-World/custom-mt-envs',vector_strategy='sync', envs_list=['env_name_1-v3', 'env_name_2-v3', 'env_name_3-v3'], seed=seed) # or vector_strategy='async'
envs = gym.make_vec('Meta-World/custom-ml-envs',vector_strategy='sync', envs_list=['env_name_1-v3', 'env_name_2-v3', 'env_name_3-v3'], seed=seed) # or vector_strategy='async'
```

## Imitation Learning Benchmarks

### BenchmarkWrapper

The `BenchmarkWrapper` is a Gymnasium wrapper designed for benchmarking imitation learning policies. It filters the environment observations to match the state representation used in imitation learning datasets:

- **pixels**: RGB image from the corner2 camera view (shape: `height x width x 3`)
- **agent_pos**: End-effector position (shape: `3`)
- **agent_gripper**: Gripper state (shape: `1`)
- **language_instruction**: Task description string

The wrapper also:
- Randomizes goal positions on each reset (Meta-World normally freezes goals after `set_task()`)
- Applies the corner2 camera position (similar to [RT-1 paper](https://arxiv.org/pdf/2206.14244))
- Terminates episodes on success for fair benchmarking (consistent with [LeRobot](https://github.com/huggingface/lerobot))

To use the BenchmarkWrapper with vectorized environments:

```python
import gymnasium as gym
import metaworld

env = gym.make_vec(
    'Meta-World/BenchmarkEasy',  # or BenchmarkMedium, BenchmarkHard, BenchmarkVeryHard, MT50
    use_benchmark_wrapper=True,
    vector_strategy='sync',
    seed=0,
    width=480,
    height=480
)

obs, info = env.reset()
# obs['pixels'].shape == (num_envs, 480, 480, 3)
# obs['agent_pos'].shape == (num_envs, 3)
# obs['agent_gripper'].shape == (num_envs, 1)
# obs['language_instruction'] == list of task description strings
```

### Policy Server

The `versatil_inference` package provides a ZMQ-based server for evaluating imitation learning policies against Meta-World benchmarks. The server:

- Runs environments in **parallel batches** (`max_parallel_envs` at a time, not all tasks at once)
- Accepts actions from a remote VersatIL client and returns observations
- Automatically handles episode resets, batch transitions, and success tracking
- Records videos of each episode (success/failure) with frame skipping for reduced storage
- Generates a `results.csv` report with per-task, per-benchmark, and overall success rates

#### Running the Server

For headless rendering (e.g., on clusters without a display), set the MuJoCo rendering backend before running:

```sh
export MUJOCO_GL=egl
```

Then start the server:

```sh
python -m versatil_inference.run_evaluation \
    --benchmark_name mt50 \
    --number_of_trials 20 \
    --max_parallel_envs 10 \
    --resolution 480 \
    --output_folder ./results \
    --seed 0
```

**Arguments:**
- `--benchmark_name`: Benchmark to evaluate (`easy`, `medium`, `hard`, `very_hard`, `mt50`)
- `--number_of_trials`: Number of episodes per task (default: `10`)
- `--max_parallel_envs`: Maximum environments to run in parallel per batch (default: `10`)
- `--output_folder`: Directory for rollout videos, trajectory CSVs, and results. If not set, results are saved in the client's checkpoint directory under `rollouts/`
- `--resolution`: Image resolution (default: `480`)
- `--seed`: Random seed for reproducibility (default: `0`)
- `--port`: ZMQ socket port (default: `5555`)
- `--compression_type`: Image compression (`raw`, `jpeg`, `png`)
- `--environments_list`: Optional list of specific environment names to evaluate (overrides benchmark)
- `--use_wandb`: Enable WandB logging (default: `False`)

#### Client Communication

The server uses a standardized VersatIL simulation protocol over ZMQ, shared with the Libero server. Clients send JSON requests and receive JSON responses.

| Route | Description |
|-------|-------------|
| `register_client` | Register a policy client (sends client name for output directory naming) |
| `get_observation` | Get current observations for all active environments |
| `send_action` | Send per-environment actions and step the simulation |

**Action format:** 4D vector per environment `[dx, dy, dz, gripper]`

**Observation response includes:**
- `status`: Server state (`WAITING_ACTION`, `CREATING_ENV`, `FINISHED`, `ERROR`)
- `reset_environment_indices`: List of environments that were just reset (episode boundary)
- `timestep`: Per-environment step counts
- `agent_view`: Camera image (per environment)
- `agent_pos`: End-effector position (3D, per environment)
- `agent_gripper`: Gripper state (1D, per environment)
- `language_instruction`: Task description string (per environment)

## Development Roadmap

We have a roadmap for future development work for Gymnasium available here: https://github.com/Farama-Foundation/Metaworld/issues/500

## Benchmark Code

Code for producing results found in the paper can be found at: https://github.com/rainx0r/metaworld-algorithms

## Citation

You can cite Meta-World using our related paper (https://openreview.net/forum?id=1de3azE606) as:

```
@inproceedings{
mclean2025metaworld,
title={Meta-World+: An Improved, Standardized, {RL} Benchmark},
author={Reginald McLean and Evangelos Chatzaroulas and Luc McCutcheon and Frank R{\"o}der and Tianhe Yu and Zhanpeng He and K.R. Zentner and Ryan Julian and J K Terry and Isaac Woungang and Nariman Farsad and Pablo Samuel Castro},
booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems Datasets and Benchmarks Track},
year={2025},
url={https://openreview.net/forum?id=1de3azE606}
}
```
