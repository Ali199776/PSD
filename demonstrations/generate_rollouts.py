import os
import pickle
import torch
import numpy as np
import matplotlib.pyplot as plt
from spinup.envs.pointbot import *
import matplotlib.patches as patches
from spinup.envs.pointbot_const import *
import argparse 
import matplotlib.cm as cm  

def load_pytorch_policy(model_path):
    model = torch.load(model_path, map_location=torch.device('cpu'))
    return model

def generate_trajectory(env, model, num_episodes=5, max_ep_len=200, save_path="trajectories"):
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    trajectories = []
    for episode in range(num_episodes):
        obs = env.reset()
        states = [obs]
        actions = []
        features = [env.feature.copy()]
        done = False
        step = 0 
        while not done and step < max_ep_len:
            with torch.no_grad():
                obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
                pi, _ = model.pi(obs_tensor.unsqueeze(0))
                action = pi.sample().squeeze().numpy()
            next_obs, _, done, _ = env.step(action)
            actions.append(action)
            states.append(next_obs)
            features.append(env.feature.copy())
            obs = next_obs
            step += 1
        trajectory = {
            "states": states,
            "actions": actions,
            "features": features
        }
        pkl_filename = os.path.join(save_path, f"trajectory_{episode}.pkl")
        with open(pkl_filename, "wb") as f:
            pickle.dump(trajectory, f)
        plt.figure()
        states_arr = np.array(states)
        plt.plot(states_arr[:, 0], states_arr[:, 2], 'b-')  
        plt.scatter([states_arr[0, 0]], [states_arr[0, 2]], c='#00FF00', s=5)  
        plt.scatter([0], [0], c='#FF0000', s=5)  
        for obs in env.obstacle.obs:
            xbound = obs.boundsx
            ybound = obs.boundsy
            rect = patches.Rectangle((xbound[0], ybound[0]),
                                   abs(xbound[1] - xbound[0]),
                                   abs(ybound[1] - ybound[0]),
                                   linewidth=1, edgecolor='#d3d3d3',
                                   facecolor='#d3d3d3', zorder=0)
            plt.gca().add_patch(rect)
        plt.xlim([env.grid[0], env.grid[1]])
        plt.ylim([env.grid[2], env.grid[3]])
        plt.title('PointBot Trajectory')
        plt.savefig(os.path.join(save_path, f"trajectory_{episode}.png"))
        plt.close()
        trajectories.append(trajectory)
        print(f"Saved trajectory {episode} with final feature 2: {features[-1][2]:.2f}")

    plt.figure()
    colors = cm.tab10(np.linspace(0, 1, len(trajectories)))  # Color map
    for i, traj in enumerate(trajectories):
        states = np.array(traj["states"])
        plt.plot(states[:, 0], states[:, 2], 
                 color=colors[i],
                 linewidth=0.8,
                 alpha=0.7)
        plt.scatter(states[0, 0], states[0, 2], 
                   color='#00FF00', s=5, zorder=2)
    for obs in env.obstacle.obs:
        xbound = obs.boundsx
        ybound = obs.boundsy
        rect = patches.Rectangle((xbound[0], ybound[0]),
                               abs(xbound[1] - xbound[0]),
                               abs(ybound[1] - ybound[0]),
                               linewidth=1, edgecolor='#d3d3d3',
                               facecolor='#d3d3d3', zorder=0)
        plt.gca().add_patch(rect)
    plt.scatter([0], [0], c='#FF0000', s=5, zorder=2)
    plt.xlim([env.grid[0], env.grid[1]])
    plt.ylim([env.grid[2], env.grid[3]])
    plt.title('All Trajectories')
    plt.savefig(os.path.join(save_path, "all_trajectories.png"))
    plt.close()
    return trajectories

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="Path to the trained policy model (.pt)")
    parser.add_argument("--num_episodes", type=int, default=30, help="Number of episodes to generate")
    parser.add_argument("--max_ep_len", type=int, default=100, help="Max steps per episode")
    parser.add_argument("--save_path", type=str, default="trajectories", help="Directory to save outputs")
    args = parser.parse_args()
    env = PointBot()
    model = load_pytorch_policy(args.model_path)
    generate_trajectory(env, model, args.num_episodes, args.max_ep_len, args.save_path)