"""
A robot that can exert force in cardinal directions. The robot's goal is to
reach the origin and it experiences zero-mean Gaussian Noise and air resistance
proportional to its velocity. State representation is (x, vx, y, vy). Action
representation is (fx, fy), and mass is assumed to be 1.
"""

import os
import pickle
import math
import os.path as osp
import numpy as np
from gym import Env
from gym import utils
from gym.spaces import Box
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import random

# from .pointbot_const import *
from pointbot_const import *
def process_action(a):
    return np.clip(a, -MAX_FORCE, MAX_FORCE)

def lqr_gains(A, B, Q, R, T):
    Ps = [Q]
    Ks = []
    for t in range(T):
        P = Ps[-1]
        Ps.append(Q + A.T.dot(P).dot(A) - A.T.dot(P).dot(B)
            .dot(np.linalg.inv(R + B.T.dot(P).dot(B))).dot(B.T).dot(P).dot(A))
    Ps.reverse()
    for t in range(T):
        Ks.append(-np.linalg.inv(R + B.T.dot(Ps[t+1]).dot(B)).dot(B.T).dot(P).dot(A))
    return Ks, Ps


class PointBot(Env, utils.EzPickle):

    def __init__(self, feature_weights=None):
        utils.EzPickle.__init__(self)
        self.hist = self.rewards = self.done = self.time = self.state = self.obs_time = None
        self.A = np.eye(4)
        self.A[2,3] = self.A[0,1] = 1
        self.A[1,1] = self.A[3,3] = 1 - AIR_RESIST
        self.B = np.array([[0,0], [1,0], [0,0], [0,1]])
        self.horizon = HORIZON
        self._max_episode_steps = HORIZON
        self.action_space = Box(-np.ones(2) * MAX_FORCE, np.ones(2) * MAX_FORCE)
        
        # Use provided feature weights or defaults
        self.feature_weights = feature_weights if feature_weights is not None else {
            'red_states': -1.0,    # Penalty for being in red states
            'white_states': 0.1,   # Small reward for being in free space
            'trash_collected': 5.0 # Larger reward for collecting trash
        }
        
        if TRASH:
            self.observation_space = Box(-np.ones(6) * np.float('inf'), np.ones(6) * np.float('inf'))
        else:
            self.observation_space = Box(-np.ones(4) * np.float('inf'), np.ones(4) * np.float('inf'))
        
        self.mode = MODE
        self.feature = [0, 1] #[red region, white space]
        self.obstacle = OBSTACLE[MODE]
        self.grid = [math.inf, -math.inf, math.inf, -math.inf]
        
        for i in range(len(self.obstacle.obs)):
            xbound = self.obstacle.obs[i].boundsx
            ybound = self.obstacle.obs[i].boundsy
            self.grid = [min(self.grid[0], xbound[0]), max(self.grid[1], xbound[1]), 
                        min(self.grid[2], ybound[0]), max(self.grid[3], ybound[1])]
        
        self.start_state = START_STATE
        if self.mode == 1:
            self.start_state = [-100, 0, 0, 0]
        
        if TRASH:
            self.bonus = TRASH_BONUS
            self.trash_taken = False
            proper = True
            self.current_trash_taken = []
            self.next_trash = self.generate_trash()
            start_state = self.generate_start()
            self.start_state = start_state + self.closest_trash(start_state)
            self.feature = [0, 1, 0] #[red region, white space, garabage collected]
    def closest_trash(self, state):
        curr = START_POS # if there are no more trash locations then heading to START_POS is used
        close_dist = math.sqrt(math.pow(self.next_trash[0] - state[0], 2) + math.pow(self.next_trash[1] - state[2], 2) * 1.0)
        curr = self.next_trash
        return [curr[0] - state[0], curr[1] - state[2]]

    def generate_trash(self):
        proper = False
        point = 0
        while(not proper):
            proper = True
            x = random.uniform(self.grid[0] + TRASH_BUFFER, self.grid[1] - TRASH_BUFFER)
            y = random.uniform(self.grid[2] + TRASH_BUFFER, self.grid[3] - TRASH_BUFFER)
            point = tuple((x, y))
            for i in range(len(self.obstacle.obs)):
                if self.obstacle.obs[i].in_obs(point, TRASH_BUFFER):
                    proper = False
        return point

    def generate_start(self):
        proper = False
        point, x, y = 0, 0, 0
        while(not proper):
            proper = True
            x = random.uniform(self.grid[0] + START_BUFFER, self.grid[1] - START_BUFFER)
            y = random.uniform(self.grid[2] + START_BUFFER, self.grid[3] - START_BUFFER)
            point = tuple((x, y))
            for i in range(len(self.obstacle.obs)):
                if self.obstacle.obs[i].in_obs(point, START_BUFFER):
                    proper = False
        return [x, 0, y, 0]

    def get_demos(self, num=10):
        demo_obs = []
        demo_acs = []
        pickle_files = []

        # for file_dir in ["demos"]:
        for file_dir in ["/home/afaraj5/pgbroil/pg-broil/demonstrations/trashbot_demos"]:
            for filename in os.listdir(file_dir):
                if filename.endswith(".pkl"):
                    pickle_files.append(file_dir + "/" + filename)

        for file in pickle_files:
            with open(file, 'rb') as handle:
                b = pickle.load(handle)
                demo_obs += [b["Good_states"]]
                demo_acs += [b["Good_actions"]]

        return demo_obs, demo_acs

    def step(self, a):
        a = process_action(a)
        self.curr_action = a
        self.trash_taken = False
        
        # Store previous feature counts
        prev_features = self.feature.copy()
        
        # Update features for current state
        self.augment_feature(self.state)
        
        next_state = self._next_state(self.state, a)
        
        # Calculate reward based on feature differences
        feature_reward = self.compute_feature_reward(prev_features)
        
        self.rewards.append(feature_reward)
        self.state = next_state
        self.time += 1
        self.hist.append(self.state)
        
        if self.obstacle.obs[0].in_obs((self.state[0], self.state[2]), TRASH_BUFFER):
            self.obs_time += 1
            
        self.done = HORIZON <= self.time
        return self.state, feature_reward, self.done, {}

    def compute_feature_reward(self, prev_features):
        # Calculate changes in features
        delta_features = [
            self.feature[0] - prev_features[0],  # Change in red states
            self.feature[1] - prev_features[1],  # Change in white states
            self.feature[2] - prev_features[2]   # Change in trash collected
        ]
        
        # Compute weighted sum of feature changes
        reward = (
            delta_features[0] * self.feature_weights['red_states'] +
            delta_features[1] * self.feature_weights['white_states'] +
            delta_features[2] * self.feature_weights['trash_collected']
        )
        
        return reward

    def determine_trash_bonus(self, state):
        if TRASH:
            t_x, t_y = state[4], state[5]
            number_collected = 0
            if math.sqrt(math.pow(t_x, 2) + math.pow(t_y, 2) * 1.0) < TRASH_RADIUS:
                self.feature[2] += 1
                self.trash_taken = True
                self.current_trash_taken.append(self.next_trash)
                self.next_trash = self.generate_trash()
            return self.bonus
        return 0

    def augment_feature(self, state):
        point = tuple((state[0], state[2]))
        obs = False
        for i in range(len(self.obstacle.obs)):
            if self.obstacle.obs[i].in_obs(point, 0): #point within obstacle region
                self.feature[0] += 1
                obs = True
        if not obs:
            self.feature[1] += 1

    def reset(self):
        if TRASH:
            self.trash_taken = False
            without_heading = self.generate_start()
            without_heading += np.random.randn(4) * NOISE_SCALE
            self.next_trash = self.generate_trash()
            self.state = np.concatenate((without_heading, self.closest_trash(without_heading)))
        else:
            self.state = self.start_state + np.random.randn(4)
        self.time = 0       #expectiation better to go through obstacle small number (2), worst case better around (50)
        self.obs_time = 0
        self.rewards = []
        self.done = False
        if TRASH:
            self.current_trash_taken = []
            self.feature = [0, 1, 0]
        else:
            self.feature = [0, 1]
        self.hist = [self.state]
        return self.state

    def _next_state(self, s, a):
        if TRASH:
            s = s[:4]
        _next = self.A.dot(s) + self.B.dot(a) + NOISE_SCALE * np.random.randn(len(s))
        if TRASH:
            return np.concatenate((_next, self.closest_trash(_next)))
        return _next

    def step_cost(self, s, a):
        if TRASH:
            s = s[:4]
            return 0
        else:
            return np.linalg.norm(np.subtract(GOAL_STATE, s)) + self.collision_cost(s)

    def collision_cost(self, obs):
        return COLLISION_COST * self.obstacle(obs)    #put this instide the dicitonary, in collision


    def plot_trajectory(self, states=None):
        if states == None:
            states = self.hist
        states = np.array(states)
        plt.scatter(states[:,0], states[:,2])
        plt.show()

    def plot_entire_trajectory(self, states=None):
        if states == None:
            states = self.hist
        states = np.array(states)
        fig, ax = plt.subplots()
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
        #add more colors for more than 10 trajs
        for i in range(len(states)):
            ax.scatter(states[i][:,0], states[i][:,2], [10]*len(states[i][:,0]), colors[i])
        num_obst = len(self.obstacle.obs)
        for i in range(num_obst):
            xbound = self.obstacle.obs[i].boundsx
            ybound = self.obstacle.obs[i].boundsy
            rect = patches.Rectangle((xbound[0],ybound[0]),abs(xbound[1] - xbound[0]),abs(ybound[1] - ybound[0]),linewidth=1, edgecolor='r',facecolor='red', fill = True)
            ax.add_patch(rect)
        ax.set_xlim([-75, 25])
        ax.set_ylim([-50, 50])
        
    def is_stable(self, s):
        if TRASH:
            s = s[:4]
        return np.linalg.norm(np.subtract(GOAL_STATE, s)) <= GOAL_THRESH

    def teacher(self):
        return PointBotTeacher(self.mode)

class PointBotTeacher(object):

    def __init__(self, mode):
        self.mode = mode
        self.env = PointBot()
        self.env.set_mode(mode)
        self.Ks, self.Ps = lqr_gains(self.env.A, self.env.B, np.eye(4), 50 * np.eye(2), HORIZON)

    def get_rollout(self):
        obs = self.env.reset()
        O, A, rewards = [obs], [], []
        noise_std = 0.2
        for i in range(HORIZON):
            if self.mode == 1:
                noise_idx = np.random.randint(int(HORIZON * 2 / 3))
                if i < HORIZON / 2:
                    action = [0.1, 0.1]
                else:
                    action = self._expert_control(obs, i)
            else:
                noise_idx = np.random.randint(int(HORIZON))
                if i < HORIZON / 4:
                    action = [0.1, 0.25]
                elif i < HORIZON / 2:
                    action = [0.4, 0.]
                elif i < HORIZON / 3 * 2:
                    action = [0, -0.5]
                else:
                    action = self._expert_control(obs, i)

            if i < noise_idx:
                action = (np.array(action) +  np.random.normal(0, noise_std, self.env.action_space.shape[0])).tolist()

            A.append(action)
            obs, reward, done, info = self.env.step(action)
            O.append(obs)
            rewards.append(reward)
            if done:
                break
        rewards = np.array(rewards)

        if self.env.is_stable(obs):
            stabilizable_obs = O
            print("REWARDS: ", rewards)
        else:
            stabilizable_obs = []
            return self.get_rollout()

        return {
            "obs": np.array(O),
            "ac": np.array(A),
            "rewards": rewards,
        }

    def _get_gain(self, t):
        return self.Ks[t]

    def _expert_control(self, s, t):
        return self._get_gain(t).dot(s)



if __name__ == '__main__':
    import argparse
    import time
    parser = argparse.ArgumentParser()
    parser.add_argument('--dem_num', type=int, default=4)
    parser.add_argument('--single', type=bool, default=False)
    args = parser.parse_args()

    # Example reward scheme
    feature_weights = {
        'red_states': -0.5,
        'white_states': 0.1,
        'trash_collected': 10.0
    }

    if args.single:
        # Initialize the teacher in "Optimal" mode
        teacher = PointBotTeacher(mode="Optimal")
        rollout = teacher.get_rollout()
        
        # Extract data
        feature = rollout["rewards"]
        states = rollout["obs"]
        actions = rollout["ac"]

        # Save the data
        dic = {"feature": feature, "states": states, "actions": actions}
        with open(f"/home/afaraj5/pgbroil/pg-broil/demonstrations/trashbot_demos/features_states_actions_{args.dem_num}.pkl", "wb") as p:
            pickle.dump(dic, p)
    else:
        # Good demonstration
        good_teacher = PointBotTeacher()
        good_rollout = good_teacher.get_rollout()
        good_feature = good_rollout["rewards"]
        good_states = good_rollout["obs"]
        good_actions = good_rollout["ac"]

        # Bad demonstration with different weights if necessary
        bad_teacher = PointBotTeacher()
        bad_rollout = bad_teacher.get_rollout()
        bad_feature = bad_rollout["rewards"]
        bad_states = bad_rollout["obs"]
        bad_actions = bad_rollout["ac"]

        # Save the data
        dic = {
            "Good_feature": good_feature,
            "Bad_feature": bad_feature,
            "Good_states": good_states,
            "Good_actions": good_actions,
            "Bad_states": bad_states,
            "Bad_actions": bad_actions
        }
        with open(f"/home/afaraj5/pgbroil/pg-broil/demonstrations/trashbot_demos/features_states_actions_{args.dem_num}.pkl", "wb") as p:
            pickle.dump(dic, p)
