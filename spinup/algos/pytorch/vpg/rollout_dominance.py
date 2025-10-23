import os
import pickle
import torch
import numpy as np
import matplotlib.pyplot as plt
from spinup.envs.pointbot import *
import matplotlib.patches as patches
from spinup.envs.pointbot_const import *
import argparse 

def load_pytorch_policy(model_path):
    model = torch.load(model_path, map_location=torch.device('cpu'))
    return model

def load_demonstrations(demos_path="/home/afaraj5/pgbroil/pg-broil/demonstrations/test_demos"):
    demo_states = []
    demo_actions = []
    demo_features = []
    pickle_files = []

    for filename in os.listdir(demos_path):
        if filename.endswith(".pkl"):
            pickle_files.append(os.path.join(demos_path, filename))

    for file in pickle_files:
        with open(file, 'rb') as handle:
            b = pickle.load(handle)
            demo_states += [b["Good_states"]]
            demo_actions += [b["Good_actions"]]
            demo_features += [b["Good_feature"]]
    
    demonstrations = [{"obs": states, "ac": actions, "features": features}
                     for states, actions, features in zip(demo_states, demo_actions, demo_features)]
    
    return demonstrations

def generate_rollouts(env, model, num_rollouts=100, max_ep_len=100):
    rollout_features = []
    
    for _ in range(num_rollouts):
        obs = env.reset()
        done = False
        step = 0
        
        while not done and step < max_ep_len:
            with torch.no_grad():
                obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
                pi, _ = model.pi(obs_tensor.unsqueeze(0))
                action = pi.sample().squeeze().numpy()
            
            next_obs, _, done, _ = env.step(action)
            obs = next_obs
            step += 1

        rollout_features.append(env.feature.copy())
    
    return np.array(rollout_features)

def calculate_demo_dominance(demo_features):
    num_demos = len(demo_features)
    demo_dominance_ratios = []

    for i, main_demo_features in enumerate(demo_features):
        demo_count = 0
        for j, other_demo_features in enumerate(demo_features):
            if i != j and all(other_demo_features <= main_demo_features):
                demo_count += 1
        demo_ratio = demo_count / (num_demos - 1)  # Subtract 1 since we exclude self
        demo_dominance_ratios.append(demo_ratio)
    
    return demo_dominance_ratios

def calculate_rollout_dominance(demo_features, rollout_features):
    num_rollouts = len(rollout_features)
    rollout_dominance_ratios = []

    for main_demo_features in demo_features:
        rollout_count = 0
        for rollout_feat in rollout_features:
            if all(rollout_feat <= main_demo_features):
                rollout_count += 1
        rollout_ratio = rollout_count / num_rollouts
        rollout_dominance_ratios.append(rollout_ratio)
    
    return rollout_dominance_ratios

def main(model_path, num_rollouts=100, max_ep_len=100, demos_path=None, num_trials=5):
    env = PointBot()
    model = load_pytorch_policy(model_path)
    
    demonstrations = load_demonstrations(demos_path)
    demo_features = np.array([demo["features"] for demo in demonstrations])
    
    demo_ratios = calculate_demo_dominance(demo_features)
    demo_stats = [np.mean(demo_ratios), np.min(demo_ratios), np.max(demo_ratios)]
    print("\nDemonstration Dominance Ratios:")
    print(f"  Mean: {demo_stats[0]:.3f}")
    print(f"  Min:  {demo_stats[1]:.3f}")
    print(f"  Max:  {demo_stats[2]:.3f}")
 
    rollout_stats = []  

    for trial in range(num_trials):
        rollout_features = generate_rollouts(env, model, num_rollouts, max_ep_len)
        rollout_ratios = calculate_rollout_dominance(demo_features, rollout_features)
        rollout_trial_stats = [np.mean(rollout_ratios), np.min(rollout_ratios), np.max(rollout_ratios)]
        rollout_stats.append(rollout_trial_stats)
        print(f"\nTrial {trial + 1} Rollout Dominance Ratios:")
        print(f"  Mean: {rollout_trial_stats[0]:.3f}")
        print(f"  Min:  {rollout_trial_stats[1]:.3f}")
        print(f"  Max:  {rollout_trial_stats[2]:.3f}")
 
    rollout_stats = np.array(rollout_stats)  
    print("\nOverall:")
    print(f"  Mean of means: {np.mean(rollout_stats[:, 0]):.3f}")
    print(f"  Mean of mins:  {np.mean(rollout_stats[:, 1]):.3f}")
    print(f"  Mean of maxs:  {np.mean(rollout_stats[:, 2]):.3f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="Path to the trained policy model")
    parser.add_argument("--num_rollouts", type=int, default=100, help="Number of rollouts to generate")
    parser.add_argument("--max_ep_len", type=int, default=100, help="Maximum episode length")
    parser.add_argument("--demos_path", type=str, help="Path to demonstration files")
    parser.add_argument("--num_trials", type=int, default=5, help="Number of times to repeat the analysis")
    
    args = parser.parse_args()
    main(args.model_path, args.num_rollouts, args.max_ep_len, args.demos_path, args.num_trials)