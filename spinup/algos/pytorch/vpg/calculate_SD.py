import os
import pickle
import torch
import numpy as np
from spinup.envs.pointbot import PointBot
import argparse

def load_pytorch_policy(model_path):
    model = torch.load(model_path, map_location=torch.device('cpu'))
    return model

def load_demonstrations(demos_path):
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

def generate_rollouts(env, model, num_rollouts=100, max_ep_len=200):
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
    K = len(imit_feats[0])
    imit_feats = np.array(imit_feats) 
    demo_feats = np.array(demo_feats)
    max_imit_feats = np.max(imit_feats, axis=0)
    max_demo_feats = np.max(demo_feats, axis=0)
    max_feats = np.maximum(max_imit_feats, max_demo_feats)
    imit_feats = imit_feats / max_feats
    demo_feats = demo_feats / max_feats
    theta = sample_theta(n_samples=N_theta, negative=negative, K=K)
    satisfy_count = 0
    c_min = -2  
    c_max = 0   
    c_values = np.linspace(c_min, c_max, N_c_values)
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

def main(model_path, num_rollouts=100, max_ep_len=100, demos_path=None, num_trials=5):
    env = PointBot()
    model = load_pytorch_policy(model_path)
    demonstrations = load_demonstrations(demos_path)
    demo_features = np.array([d["features"] for d in demonstrations])
    psd_results = []
    for trial in range(num_trials):
        rollout_features = generate_rollouts(env, model, num_rollouts, max_ep_len)
        psd_result = psd_measure(rollout_features, demo_features)
        psd_results.append(psd_result)
        print(f"trial {trial + 1} PSD measure: {psd_result:.2f}%")
    mean_psd = np.mean(psd_results)
    print(f"\nmean PSD: {mean_psd:.2f}%")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="Path to the trained policy model")
    parser.add_argument("--num_rollouts", type=int, default=100, help="Number of rollouts to generate")
    parser.add_argument("--max_ep_len", type=int, default=100, help="Maximum episode length")
    parser.add_argument("--demos_path", type=str, required=True, help="Path to demonstration files")
    parser.add_argument("--num_trials", type=int, default=10, help="Number of times to repeat the measurement")
    args = parser.parse_args()
    main(args.model_path, args.num_rollouts, args.max_ep_len, args.demos_path, args.num_trials)