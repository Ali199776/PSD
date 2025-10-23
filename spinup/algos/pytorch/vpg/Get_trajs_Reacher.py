import os
import sys
import argparse
import time
import pickle
import numpy as np
import torch
import torch.nn as nn
import cv2
import imageio.v2 as imageio
sys.path.insert(0, os.path.expanduser('~/dm_overlay'))
from SAC_Reacher import DMControlGymWrapper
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
        return [state_dim, 64, 64, 64, 64, action_dim] 
    weight_keys.sort(key=lambda x: int(x.split('.')[2 if key_prefix == 'pi.mu_net.' else 1]))
    layer_sizes = [state_dim]
    for key in weight_keys:
        weight_tensor = state_dict[key]
        if len(weight_tensor.shape) == 2:
            output_size, input_size = weight_tensor.shape
            layer_sizes.append(output_size)
    if len(layer_sizes) < 2:
        return [state_dim, 64, 64, 64, 64, action_dim]  
    if layer_sizes[-1] != action_dim:
        last_weight_key = weight_keys[-1]
        last_weight = state_dict[last_weight_key]
        if last_weight.shape[0] == action_dim:
            layer_sizes[-1] = action_dim
        else:
            layer_sizes.append(action_dim)
    return layer_sizes

def remap_state_dict(state_dict, layer_sizes):
    new_state_dict = {}
    ac_weight_keys = [k for k in state_dict.keys() if 'weight' in k and k.startswith('pi.mu_net.')]
    if ac_weight_keys:
        weight_keys = sorted(ac_weight_keys, key=lambda x: int(x.split('.')[2]))
        bias_keys = sorted([k for k in state_dict.keys() if 'bias' in k and k.startswith('pi.mu_net.')],
                          key=lambda x: int(x.split('.')[2]))
        if 'pi.log_std' in state_dict:
            new_state_dict['log_std'] = state_dict['pi.log_std']
    else:
        weight_keys = sorted([k for k in state_dict.keys() if 'weight' in k and k.startswith('policy.')], 
                            key=lambda x: int(x.split('.')[1]))
        bias_keys = sorted([k for k in state_dict.keys() if 'bias' in k and k.startswith('policy.')],
                          key=lambda x: int(x.split('.')[1]))
        if 'log_std' in state_dict:
            new_state_dict['log_std'] = state_dict['log_std']
    for i, (w_key, b_key) in enumerate(zip(weight_keys, bias_keys)):
        new_idx = i * 2 
        new_w_key = f'policy.{new_idx}.weight'
        new_b_key = f'policy.{new_idx}.bias'
        new_state_dict[new_w_key] = state_dict[w_key]
        new_state_dict[new_b_key] = state_dict[b_key]
    return new_state_dict

def load_policy(policy_path, deterministic=False, device='cpu'):
    if not os.path.exists(policy_path):
        raise FileNotFoundError(f"Policy file not found: {policy_path}")
    dummy_env = DMControlGymWrapper(domain_name='reacher', task_name='easy')
    state_dim  = dummy_env.observation_space.shape[0]
    action_dim = dummy_env.action_space.shape[0]
    max_action = float(dummy_env.action_space.high[0])
    state_dict = torch.load(policy_path, map_location=device)
    if 'state_dict' in state_dict:
        state_dict = state_dict['state_dict']
    layer_sizes = extract_architecture_from_state_dict(state_dict, state_dim, action_dim)
    actor = FlexibleActor(state_dim, action_dim, max_action, layer_sizes).to(device)
    remapped_state_dict = remap_state_dict(state_dict, layer_sizes)
    missing_keys, unexpected_keys = actor.load_state_dict(remapped_state_dict, strict=False)
    if missing_keys:
        print(f"Missing keys when loading state dict: {missing_keys}")
    if unexpected_keys:
        print(f"Unexpected keys when loading state dict: {unexpected_keys}")
    actor.eval()
    def get_action(state):
        with torch.no_grad():
            state_t = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            action, _ = actor(state_t, deterministic=deterministic, with_logprob=False)
            return action.cpu().numpy().squeeze(0)
    return get_action, dummy_env 

def visualize_reacher_trajectories(policy_path, out_dir, n_episodes=1, device='cpu', 
                        trail_color=(0, 255, 0), trail_thickness=2, point_size=3,
                        overlay_alpha=0.7):
    get_action, _ = load_policy(policy_path, deterministic=False, device=device)
    env = DMControlGymWrapper(domain_name='reacher', task_name='easy')
    os.makedirs(out_dir, exist_ok=True)
    os.environ['MUJOCO_GL'] = 'egl'  
    physics = env.env.physics
    for ep in range(n_episodes):
        o = env.reset()
        done = False
        finger_positions = []
        frames = []
        step_count = 0
        while not done:
            frame = env.render(mode='rgb_array')
            frames.append(frame)
            finger_pos = physics.named.data.geom_xpos['finger'][:2]
            finger_positions.append((finger_pos[0], finger_pos[1], step_count))
            a = get_action(o)
            o2, r, done, info = env.step(a)
            o = o2
            step_count += 1
        if not frames:
            print(f"No frames were rendered for episode {ep}")
            continue
        final_frame = frames[-1].copy()
        create_trajectory_image(
            final_frame, 
            finger_positions, 
            os.path.join(out_dir, f"traj_basic_ep{ep}.png"),
            trail_color, 
            trail_thickness,
            point_size,
            overlay_alpha
        )
        print(f"Episode {ep}:")
        print(f"Created trajectory visualization")
        video_dir = os.path.join(out_dir, "videos")
        os.makedirs(video_dir, exist_ok=True)
        video_path = os.path.join(video_dir, f"episode_{ep}.mp4")
        imageio.mimsave(video_path, frames, fps=30)
        print(f"  Saved video to {video_path}")

def create_trajectory_image(frame, positions, output_path, 
                           trail_color=(0, 255, 0), 
                           trail_thickness=2,
                           point_size=3,
                           overlay_alpha=0.7):
    h, w = frame.shape[:2]
    overlay = np.zeros_like(frame)
    pixel_positions = convert_to_pixels(positions, h, w)
    for i in range(1, len(pixel_positions)):
        cv2.line(overlay, 
                pixel_positions[i-1][:2], 
                pixel_positions[i][:2], 
                trail_color, 
                trail_thickness)
    for pos in pixel_positions:
        cv2.circle(overlay, pos[:2], point_size, trail_color, -1)
    result = cv2.addWeighted(frame, 1.0, overlay, overlay_alpha, 0)
    cv2.imwrite(output_path, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))

def convert_to_pixels(positions, height, width):
    center_x, center_y = width // 2, height // 2
    scale_factor = min(width, height) * 0.8 / 0.6 
    pixel_positions = []
    for x, y, step in positions:
        px = int(center_x + x * scale_factor)
        py = int(center_y - y * scale_factor) 
        pixel_positions.append((px, py, step))
    return pixel_positions

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("policy_path")
    p.add_argument("-o", "--outdir", default="results")
    p.add_argument("-n", "--episodes", type=int, default=1)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--trail-color", nargs=3, type=int, default=[0, 255, 0])
    p.add_argument("--trail-thickness", type=int, default=2)
    args = p.parse_args()
    device = 'cuda' if args.gpu and torch.cuda.is_available() else 'cpu'
    visualize_reacher_trajectories(
        args.policy_path,
        out_dir=args.outdir,
        n_episodes=args.episodes,
        device=device,
        trail_color=tuple(args.trail_color),
        trail_thickness=args.trail_thickness
    )