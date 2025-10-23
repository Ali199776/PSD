import os
import pickle
import torch
import torch.nn as nn
import numpy as np
from SAC_Reacher import DMControlGymWrapper
import argparse
from gym.vector import AsyncVectorEnv

class FlexibleActor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action, layer_sizes=None):
        super(FlexibleActor, self).__init__()
        if layer_sizes is None:
            layer_sizes = [state_dim, 64, 64, 64, action_dim]
        layers = []
        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i+1]))
            if i < len(layer_sizes) - 2:
                layers.append(nn.ReLU())
        self.policy = nn.Sequential(*layers)
        self.max_action = max_action
        self.log_std = nn.Parameter(torch.zeros(action_dim))
    def forward(self, state, deterministic=False, with_logprob=True):
        mean = self.policy(state)
        if deterministic:
            action = torch.tanh(mean) * self.max_action
            log_prob = None
        else:
            std = torch.exp(self.log_std)
            normal = torch.distributions.Normal(mean, std)
            x_t = normal.rsample()
            action = torch.tanh(x_t) * self.max_action
            if with_logprob:
                log_prob = normal.log_prob(x_t).sum(axis=-1, keepdim=True)
                log_prob -= torch.log(1 - action.pow(2) + 1e-6).sum(axis=-1, keepdim=True)
            else:
                log_prob = None
        return action, log_prob

def extract_architecture_from_state_dict(state_dict, state_dim, action_dim):
    bc_weight_keys = [key for key in state_dict.keys() if 'weight' in key and key.startswith('policy.')]
    ac_weight_keys = [key for key in state_dict.keys() if 'weight' in key and key.startswith('pi.mu_net.')]
    if ac_weight_keys:
        weight_keys = ac_weight_keys
        key_prefix = 'pi.mu_net.'
    elif bc_weight_keys:
        weight_keys = bc_weight_keys
        key_prefix = 'policy.'
    else:
        return [state_dim, 64, 64, 64, action_dim]  
    weight_keys.sort(key=lambda x: int(x.split('.')[2 if key_prefix == 'pi.mu_net.' else 1]))
    layer_sizes = [state_dim]
    for key in weight_keys:
        weight_tensor = state_dict[key]
        if len(weight_tensor.shape) == 2:
            output_size, input_size = weight_tensor.shape
            layer_sizes.append(output_size)
    if len(layer_sizes) < 2:
        return [state_dim, 64, 64, 64, action_dim]
    if layer_sizes[-1] != action_dim:
        last_weight_key = weight_keys[-1]
        last_weight = state_dict[last_weight_key]
        if last_weight.shape[0] == action_dim:
            layer_sizes[-1] = action_dim
        else:
            layer_sizes.append(action_dim)
    return layer_sizes

def make_env(domain_name, task_name):
    def _init():
        env = DMControlGymWrapper(domain_name=domain_name, task_name=task_name)
        return env
    return _init

def load_pytorch_policy(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Policy file not found: {model_path}")
    temp_env = DMControlGymWrapper(domain_name='reacher', task_name='easy')
    state_dim = temp_env.observation_space.shape[0]
    action_dim = temp_env.action_space.shape[0]
    max_action = float(temp_env.action_space.high[0])
    env_info = {
        'state_dim': state_dim,
        'action_dim': action_dim,
        'max_action': max_action
    }
    state_dict = torch.load(model_path, map_location=torch.device('cpu'))
    if isinstance(state_dict, dict) and 'state_dict' in state_dict:
        state_dict = state_dict['state_dict']
    if not isinstance(state_dict, dict):
        return state_dict, env_info
    layer_sizes = extract_architecture_from_state_dict(state_dict, state_dim, action_dim)
    actor = FlexibleActor(state_dim, action_dim, max_action, layer_sizes)
    if any(key.startswith('pi.mu_net') for key in state_dict.keys()):
        new_state_dict = {}
        for i in range(len(layer_sizes)-1):
            ac_weight_key = f'pi.mu_net.{i*2}.weight'
            ac_bias_key = f'pi.mu_net.{i*2}.bias'
            actor_weight_key = f'policy.{i*2}.weight'
            actor_bias_key = f'policy.{i*2}.bias'
            if ac_weight_key in state_dict:
                new_state_dict[actor_weight_key] = state_dict[ac_weight_key]
            if ac_bias_key in state_dict:
                new_state_dict[actor_bias_key] = state_dict[ac_bias_key]
        if 'pi.log_std' in state_dict:
            new_state_dict['log_std'] = state_dict['pi.log_std']
        actor.load_state_dict(new_state_dict, strict=False)
    else:
        actor.load_state_dict(state_dict, strict=False)
    actor.eval()
    return actor, env_info

def normalize_path(path):
    if path.startswith('/'):
        return path
    else:
        return os.path.join(os.getcwd(), path)

def load_demonstrations(demos_path):
    demos_path = normalize_path(demos_path)
    episodes = []
    if os.path.isfile(demos_path) and demos_path.endswith(".pkl"):
        with open(demos_path, 'rb') as f:
            data = pickle.load(f)
        obs_all = data['observations']
        ac_all = data['actions']
        ep_ids = data['episode_ids']
        for ep in np.unique(ep_ids):
            idx = np.where(ep_ids == ep)[0]
            states = obs_all[idx]
            acts = ac_all[idx]
            dists_to_targ = np.linalg.norm(states[:, 2:4], axis=1)  
            dists_to_obs = np.linalg.norm(states[:, 4:6], axis=1)   
            cum_targ = dists_to_targ.sum() 
            cum_obs = dists_to_obs.sum()  
            episodes.append({
                "obs": states,
                "ac": acts,
                "features": np.array([cum_targ, cum_obs], dtype=np.float32)
            })
    elif os.path.isdir(demos_path):
        for fn in os.listdir(demos_path):
            if not fn.endswith(".pkl"):
                continue
            with open(os.path.join(demos_path, fn), 'rb') as f:
                data = pickle.load(f)
            obs_all = data['observations']
            ac_all = data['actions']
            ep_ids = data['episode_ids']
            for ep in np.unique(ep_ids):
                idx = np.where(ep_ids == ep)[0]
                states = obs_all[idx]
                acts = ac_all[idx]
                dists_to_targ = np.linalg.norm(states[:, 2:4], axis=1)
                dists_to_obs = np.linalg.norm(states[:, 4:6], axis=1)
                cum_targ = dists_to_targ.sum()
                cum_obs = dists_to_obs.sum()
                episodes.append({
                    "obs": states,
                    "ac": acts,
                    "features": np.array([cum_targ, cum_obs], dtype=np.float32)
                })
    else:
        raise ValueError(f"Path {demos_path} is neither a .pkl file nor a directory")
    return episodes

def generate_rollouts(env, model, num_rollouts=100, max_ep_len=1000):
    rollout_features = []
    for i in range(num_rollouts):
        obs = env.reset()
        done = False
        step = 0 
        features = np.zeros(2, dtype=np.float32) 
        while not done and step < max_ep_len:
            with torch.no_grad():
                obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
                if hasattr(model, 'pi'):
                    pi, _ = model.pi(obs_tensor.unsqueeze(0))
                    action = pi.sample().squeeze().numpy()
                else:
                    action, _ = model(obs_tensor.unsqueeze(0), deterministic=False)
                    action = action.squeeze().numpy()
            next_obs, _, done, _ = env.step(action)
            dists_to_targ = np.linalg.norm(obs[2:4]) 
            dists_to_obs = np.linalg.norm(obs[4:6]) 
            features[0] += dists_to_targ
            features[1] += dists_to_obs
            obs = next_obs
            step += 1
        rollout_features.append(features)
    return np.array(rollout_features)

def generate_parallel_rollouts(env, model, num_rollouts=100, max_ep_len=200):
    n_envs = env.num_envs
    n_batches = int(np.ceil(num_rollouts / n_envs))
    total_rollouts_to_run = n_batches * n_envs
    rollout_features = []
    rollouts_completed = 0
    for batch in range(n_batches):
        observations = env.reset()
        dones = np.zeros(n_envs, dtype=bool)
        all_terminated = np.zeros(n_envs, dtype=bool)
        steps = np.zeros(n_envs, dtype=int)
        features = np.zeros((n_envs, 2), dtype=np.float32)
        while not all_terminated.all() and steps.max() < max_ep_len:
            active_envs = ~all_terminated
            if active_envs.any():
                with torch.no_grad():
                    obs_tensor = torch.as_tensor(observations[active_envs], dtype=torch.float32)
                    if hasattr(model, 'pi'):
                        pi, _ = model.pi(obs_tensor)
                        actions = pi.sample().numpy()
                    else:
                        actions_tensor, _ = model(obs_tensor, deterministic=False)
                        actions = actions_tensor.numpy()
                full_actions = np.zeros((n_envs, env.single_action_space.shape[0]))
                full_actions[active_envs] = actions
                next_observations, rewards, dones, infos = env.step(full_actions)
                for i in range(n_envs):
                    if not all_terminated[i]:
                        dists_to_targ = np.linalg.norm(observations[i, 2:4])  
                        dists_to_obs = np.linalg.norm(observations[i, 4:6])  
                        features[i, 0] += dists_to_targ
                        features[i, 1] += dists_to_obs
                        steps[i] += 1
                        if dones[i] or steps[i] >= max_ep_len:
                            all_terminated[i] = True
                            rollouts_completed += 1
                            if len(rollout_features) < num_rollouts:
                                rollout_features.append(features[i].copy())
                observations = next_observations
        for i in range(n_envs):
            if not all_terminated[i] and len(rollout_features) < num_rollouts:
                rollout_features.append(features[i].copy())
                rollouts_completed += 1
    rollout_features = np.array(rollout_features[:num_rollouts])
    return rollout_features

def sample_theta(n_samples=1000, negative=True, K=3):
    samples = np.random.choice(np.linspace(0, 2*n_samples, (K-1)*n_samples, dtype=int),
                              size=[n_samples, K-1],
                              replace=False)
    samples = np.sort(samples, axis=1)
    samples = np.hstack((samples, (2*n_samples - samples[:,-1]).reshape(n_samples,1)))
    for i in range(-2, -K, -1):
        samples[:,i] = samples[:,i] - samples[:,i-1]
    if negative:
        return (-samples.astype(float)/(2*n_samples))
    else:
        return (samples.astype(float)/(2*n_samples))

def psd_measure(imit_feats, demo_feats, negative=True, N_theta=1000, N_c_values=1000):
    K = imit_feats.shape[1]  
    imit_feats = np.array(imit_feats) 
    demo_feats = np.array(demo_feats)
    max_imit_feats = np.max(imit_feats, axis=0)
    max_demo_feats = np.max(demo_feats, axis=0)
    max_feats = np.maximum(max_imit_feats, max_demo_feats)
    print(f"Imitation feature ranges: min={np.min(imit_feats, axis=0)}, max={max_imit_feats}")
    print(f"Demo feature ranges: min={np.min(demo_feats, axis=0)}, max={max_demo_feats}")
    max_feats = np.where(max_feats > 0, max_feats, 1.0)
    imit_feats = imit_feats / max_feats
    demo_feats = demo_feats / max_feats
    theta = sample_theta(n_samples=N_theta, negative=negative, K=K)
    sample_imit_rewards = np.dot(imit_feats[:min(10, len(imit_feats))], theta[:min(10, N_theta)].T)
    sample_demo_rewards = np.dot(demo_feats[:min(10, len(demo_feats))], theta[:min(10, N_theta)].T)
    all_sample_rewards = np.concatenate([sample_imit_rewards.flatten(), sample_demo_rewards.flatten()])
    reward_min = np.min(all_sample_rewards)
    reward_max = np.max(all_sample_rewards)
    c_buffer = (reward_max - reward_min) * 0.2 
    # c_min = reward_min - c_buffer
    # c_max = reward_max + c_buffer
    c_min = -1.1
    c_max = 0
    print(f"Auto-adjusted c range: [{c_min:.4f}, {c_max:.4f}]")
    c_values = np.linspace(c_min, c_max, N_c_values)
    satisfy_count = 0
    for th in theta:
        demo_rewards = np.dot(demo_feats, th)  
        imit_rewards = np.dot(imit_feats, th) 
        condition_satisfied_for_all_c = True
        for c in c_values:
            p_demo = np.mean(demo_rewards > c)
            p_imit = np.mean(imit_rewards > c) 
            if p_imit < p_demo:
                condition_satisfied_for_all_c = False
                break    
        if condition_satisfied_for_all_c:
            satisfy_count += 1
    return (satisfy_count / N_theta) * 100

def main(model_path, num_rollouts=100, max_ep_len=1000, demos1_path=None, demos2_path=None, 
         num_trials=5, num_envs=8):
    model, env_info = load_pytorch_policy(model_path)
    env_fns = [make_env(domain_name='reacher', task_name='easy') for _ in range(num_envs)]
    vec_env = AsyncVectorEnv(env_fns)  
    demos1 = load_demonstrations(demos1_path)
    demos2 = load_demonstrations(demos2_path)
    demonstrations = demos1 + demos2
    if not demonstrations:
        print("No demonstrations loaded")
        return
    demo_features = np.array([d["features"] for d in demonstrations])
    psd_results = []
    for trial in range(num_trials):
        print(f"\nStarting trial {trial + 1}/{num_trials}")
        rollout_features = generate_parallel_rollouts(vec_env, model, num_rollouts, max_ep_len)
        print(f"Generated {len(rollout_features)} rollouts with feature shape {rollout_features.shape}")
        psd_result = psd_measure(rollout_features, demo_features)
        psd_results.append(psd_result)
        print(f"Trial {trial + 1} PSD measure: {psd_result:.2f}%")
    mean_psd = np.mean(psd_results)
    std_psd = np.std(psd_results)
    print(f"\nMean PSD: {mean_psd:.2f}% (±{std_psd:.2f})")
    
    vec_env.close()
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--num_rollouts", type=int, default=100)
    parser.add_argument("--max_ep_len", type=int, default=1000)
    parser.add_argument("--demos1_path", type=str, required=True)
    parser.add_argument("--demos2_path", type=str, required=True)
    parser.add_argument("--num_trials", type=int, default=5)
    parser.add_argument("--num_envs", type=int, default=50)
    args = parser.parse_args()
    main(args.model_path, args.num_rollouts, args.max_ep_len, args.demos1_path, args.demos2_path, args.num_trials, args.num_envs)