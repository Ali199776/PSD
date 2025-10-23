# Imitation Beyond Expectation Using Pluralistic Stochastic Dominance:

## Installation 

This codebase requires two separate conda environments due to different dependencies used by the underlying algorithms.

Follow these steps for creating the environment to run the gridworld experiments:
- conda create -n grid_env python=3.9.0
- conda activate grid_env
- pip install -r gridworld_requirements.txt

Follow these steps for creating the environment to run the pointbot and Reacher experiments:
- conda create -n psd_env python=3.9.21
- conda activate psd_env
- conda install -c conda-forge mpi4py
- pip install -r requirements_pointbot_reacher.txt
- install PyTorch:
  ```bash
  pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1+cu113 -f https://download.pytorch.org/whl/cu113/torch_stable.html
  ```
- pip install -e .
- configure environment variables:
  ```bash
  chmod +x setup_env_vars.sh
  ./setup_env_vars.sh
  ```
## GridWorld
To run the GridWorld experiments, leading to results from Table 1 and fIgoigure 7, activate grid_env and then:
- python GridWorld/2d_multiple_seed.py

## PointBot
To run the PointBot experiments, activate psd_env and then:
- to get the BC policy run:
    - python spinup/algos/pytorch/vpg/poinbot_BC.py
- to train PSD policy with alpha optimization:
    - python spinup/algos/pytorch/vpg/psd_pointbot_alpha.py
    - make sure you pass the demosntrations from demonstrations/pointbot_demos
- to evaluate a policy and generate numbers in Pareto section of table 2:
    - python spinup/algos/pytorch/vpg/rollout_dominance.py
    - pass demosntrations from demonstrations/test_demos
- to evaluate a policy and genrate numbers in Stochastic section of table2:
    - python spinup/algos/pytorch/vpg/calculate_SD.py
    - pass demosntrations from demonstrations/test_demos

## Reacher
To run the PointBot experiments, activate psd_env and then:
- To train the RL agent and get the initial train demonstrations:
    - python spinup/algos/pytorch/vpg/SAC_Reacher.py
- to get the BC policy run:
    - python spinup/algos/pytorch/vpg/BC_Reacher.py
    - you can pass train demonstrations from Reacher_demonstration folder
- to train PSD policy with alpha optimization:
    - python spinup/algos/pytorch/vpg/psd_reacher_alpha.py
    - you can pass train demonstrations from Reacher_demonstration folder
- to evaluate a policy and generate numbers in Pareto section of table 2:
    - python spinup/algos/pytorch/vpg/Rollout_Dominance_Reacher.py
    - pass test demosntrations from Reacher_demonstration folder
- to evaluate a policy and genrate numbers in Stochastic section of table2:
    - python spinup/algos/pytorch/vpg/Calculate_SD_Reacher.py
    - pass test demosntrations from Reacher_demonstration folder

## Trajectory videos
Trajectory videos from BC and PSD policies for Reacher environment are available at Trajectory_videos foler. 