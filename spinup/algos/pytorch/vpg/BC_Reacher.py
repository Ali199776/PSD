import os
import time
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader
import gym
from SAC_Reacher import DMControlGymWrapper
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"using device: {device}")

class BCPolicy(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_sizes=[64, 64, 64, 64], activation=nn.ReLU):
        super(BCPolicy, self).__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        layers = []
        prev_size = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev_size, h))
            layers.append(activation())
            prev_size = h
        layers.append(nn.Linear(prev_size, act_dim))
        self.policy = nn.Sequential(*layers)
        self.log_std = nn.Parameter(torch.zeros(act_dim))   
    def forward(self, obs):
        if isinstance(obs, np.ndarray):
            obs = torch.FloatTensor(obs).to(device)
        mean = self.policy(obs)
        std = torch.exp(self.log_std)
        return torch.distributions.Normal(mean, std)
    
    def get_action(self, obs, deterministic=False):
        with torch.no_grad():
            pi = self.forward(obs)
            if deterministic:
                action = pi.mean
            else:
                action = pi.sample()    
            return action.cpu().numpy()
        
class DemonstrationDataset(Dataset):
    def __init__(self, observations, actions):
        self.observations = observations
        self.actions = actions
        
    def __len__(self):
        return len(self.observations)
    
    def __getitem__(self, idx):
        return {
            'obs': torch.FloatTensor(self.observations[idx]),
            'action': torch.FloatTensor(self.actions[idx])
        }

def load_demonstrations(demos_paths, k_episodes=2):
    if isinstance(demos_paths, str):
        demos_paths = [demos_paths]  
    all_observations = []
    all_actions = []
    all_episode_ids = []
    episode_offset = 0
    for demo_path in demos_paths:
        with open(demo_path, 'rb') as f:
            demos = pickle.load(f)
        observations = demos['observations']
        actions = demos['actions']
        episode_ids = demos['episode_ids']

        if k_episodes is not None:
            unique_episodes = np.unique(episode_ids)
            if len(unique_episodes) > k_episodes:
                episodes_to_keep = unique_episodes[:k_episodes]
                mask = np.isin(episode_ids, episodes_to_keep)
                observations = observations[mask]
                actions = actions[mask]
                episode_ids = episode_ids[mask]

        if len(all_episode_ids) > 0:
            episode_ids = episode_ids + episode_offset
            
        all_observations.append(observations)
        all_actions.append(actions)
        all_episode_ids.append(episode_ids)
        episode_offset = max(episode_ids) + 1 

    combined_observations = np.concatenate(all_observations)
    combined_actions = np.concatenate(all_actions)
    combined_episode_ids = np.concatenate(all_episode_ids)
    return combined_observations, combined_actions, combined_episode_ids

def compute_grad_norm(model):
    total_norm = 0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    return total_norm ** 0.5

def evaluate_policy(policy, env, n_eval_episodes=10, render=False):
    returns = []
    episode_lengths = []
    for i in range(n_eval_episodes):
        obs = env.reset()
        done = False
        total_reward = 0
        steps = 0
        while not done:
            if render:
                env.render()
            action = policy.get_action(obs, deterministic=False)
            obs, reward, done, _ = env.step(action)
            total_reward += reward
            steps += 1
        returns.append(total_reward)
        episode_lengths.append(steps)
    return {
        'mean_return': np.mean(returns),
        'std_return': np.std(returns),
        'mean_length': np.mean(episode_lengths),
        'std_length': np.std(episode_lengths)
    }

def train_bc_agent(demos_path, 
                  epochs=100,
                  batch_size=256,
                  lr=3e-4,
                  hidden_sizes=[64, 64, 64, 64],
                  eval_interval=100,
                  n_eval_episodes=10,
                  save_path="bc_policy_64*4.pt",
                  render_eval=False):
    observations, actions, episode_ids = load_demonstrations(demos_path, k_episodes=2)
    env = DMControlGymWrapper(domain_name='reacher', task_name='easy')
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    dataset = DemonstrationDataset(observations, actions)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    policy = BCPolicy(obs_dim, act_dim, hidden_sizes=hidden_sizes).to(device)
    optimizer = Adam(policy.parameters(), lr=lr)
    start_time = time.time()
    best_eval_return = -float('inf')
    for epoch in range(epochs):
        policy.train()
        epoch_losses = []
        epoch_grad_norms = []
        for batch in dataloader:
            obs = batch['obs'].to(device)
            actions = batch['action'].to(device)
            policy_dist = policy(obs)
            log_probs = policy_dist.log_prob(actions).sum(dim=1)
            loss = -log_probs.mean()
            optimizer.zero_grad()
            loss.backward()
            grad_norm = compute_grad_norm(policy)
            epoch_grad_norms.append(grad_norm)
            optimizer.step()
            epoch_losses.append(loss.item())
        avg_loss = np.mean(epoch_losses)
        avg_grad_norm = np.mean(epoch_grad_norms)
        print(f"Epoch {epoch}/{epochs} | Loss: {avg_loss:.4f} | Grad Norm: {avg_grad_norm:.4f}")
        if epoch % eval_interval == 0 or epoch == epochs - 1:
            base_name, ext = os.path.splitext(save_path)
            save_filename = f"{base_name}_epoch{epoch}{ext}"
            torch.save(policy.state_dict(), save_filename)
            print(f"Policy saved to {save_filename}")
    policy.eval()
    eval_stats = evaluate_policy(policy, env, n_eval_episodes * 2, render_eval)
    print("\nFinal Evaluation Results:")
    print(f"Mean Return: {eval_stats['mean_return']:.2f} ± {eval_stats['std_return']:.2f}")
    print(f"Mean Episode Length: {eval_stats['mean_length']:.2f} ± {eval_stats['std_length']:.2f}")
    print(f"Best policy saved to {save_path}")
    return policy

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demos", nargs='+', type=str, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--eval_interval", type=int, default=100)
    parser.add_argument("--n_eval", type=int, default=10)
    parser.add_argument("--save_path", type=str, default="bc_policy.pt")
    parser.add_argument("--output_dir", type=str, default="./bc")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    full_save_path = os.path.join(args.output_dir, args.save_path)
    train_bc_agent(
        demos_path=args.demos,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        eval_interval=args.eval_interval,
        n_eval_episodes=args.n_eval,
        save_path=full_save_path,  
        render_eval=args.render
    )