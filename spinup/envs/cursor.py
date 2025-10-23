import gym
from gym import spaces
import numpy as np
import matplotlib.pyplot as plt

import pygame

# Constants
TIME_PENALTY_SCALE = 10  # Smaller time penalty for less negative reward per step
DIST_REWARD_SCALE = 1.5  # Larger distance reward for larger positive reward per step
EPSILON = 5.0  # Larger tolerance for reaching the goal
ACTION_SCALE = 20  # Increased action scale for quicker movement
MAX_STEPS = 100  # Maximum number of steps before episode termination
START_STATE = [-450.0, 0.0]
GOAL_STATE = [0.0, 0.0]
XLIMS = [-500.0, 200.0]
YLIMS = [-100.0, 100.0]
HEIGHT = 700
WIDTH = 200

MAXENT_REW_WEIGHTS = [
    0.000035,  # x^2
    0.000035,  # y^2
    0.005,  # vx^2
    0.2,  # vy^2
    0.08,  # ax^2
    0.8,  # ay^2
]


class CursorPointingEnv(gym.Env):
    """
    Custom Gym environment for path finding.

    Attributes:
        width (int): Width of the environment.
        height (int): Height of the environment.
        x_min (float): Minimum x-coordinate value.
        x_max (float): Maximum x-coordinate value.
        y_min (float): Minimum y-coordinate value.
        y_max (float): Maximum y-coordinate value.
        start_state (np.array): Starting position of the agent.
        goal_state (np.array): Goal position of the agent.
        use_true_reward (bool): Flag indicating whether to use true reward or linear reward.
        epsilon (float): Tolerance for reaching the goal.
        observation_space (gym.spaces.Box): Observation space of the environment.
        action_space (gym.spaces.Box): Action space of the environment.
        agent_pos (np.array): Current position of the agent.
        prev_pos (np.array): Previous position of the agent.
        prev_vel (np.array): Previous velocity of the agent.
        max_steps (int): Maximum number of steps before episode termination.
        current_steps (int): Current number of steps taken in the episode.
        render_mode (bool): Flag indicating whether to render the environment using PyGame.
        window_size (tuple): Size of the PyGame window.
        screen (pygame.Surface): PyGame screen object.
        clock (pygame.time.Clock): PyGame clock object.
    """

    def __init__(self, use_true_reward=True, render_mode=False):
        """
        Initialize the CursorPointingEnv.

        Args:
            use_true_reward (bool, optional): Flag indicating whether to use true reward or linear reward.
                Defaults to True.
            render_mode (bool, optional): Flag indicating whether to render the environment using PyGame.
                Defaults to False.
        """
        super(CursorPointingEnv, self).__init__()

        self.width = HEIGHT
        self.height = WIDTH
        self.x_min, self.x_max = XLIMS
        self.y_min, self.y_max = YLIMS
        self.start_state = np.array(START_STATE)
        self.goal_state = np.array(GOAL_STATE)
        self.epsilon = EPSILON
        self.use_true_reward = use_true_reward

        self.observation_space = spaces.Box(
            low=np.array([self.x_min, self.y_min, -np.inf, -np.inf, -np.inf, -np.inf]),
            high=np.array([self.x_max, self.y_max, np.inf, np.inf, np.inf, np.inf]),
            dtype=np.float32,
        )

        self.action_space = spaces.Box(
            low=-ACTION_SCALE, high=ACTION_SCALE, shape=(2,), dtype=np.float32
        )

        self.agent_pos = np.copy(self.start_state)
        self.prev_pos = np.copy(self.agent_pos)
        self.prev_vel = np.array([0.0, 0.0])

        self.max_steps = MAX_STEPS
        self.current_steps = 0
        self.render_mode = render_mode

        self.window_size = (self.width, self.height)
        self.screen = None
        self.clock = None

    def reset(self):
        """
        Reset the environment.

        Returns:
            np.array: Initial observation.
        """
        self.current_steps = 0
        self.agent_pos = np.copy(self.start_state)
        self.prev_pos = np.copy(self.agent_pos)
        self.prev_vel = np.array([0.0, 0.0])
        self.solved = False
        self._last_reward = 0
        return self._get_observation()

    def _get_observation(self):
        """
        Get the current observation.

        Returns:
            np.array: Current observation.
        """
        velocity = self.agent_pos - self.prev_pos
        acceleration = velocity - self.prev_vel

        self.prev_vel = velocity
        self.prev_pos = np.copy(self.agent_pos)

        return np.concatenate([self.agent_pos, velocity, acceleration])

    def _get_true_reward(self, dist_to_goal):
        """
        Calculate the true reward based on the distance to the goal.

        Args:
            dist_to_goal (float): Distance to the goal.

        Returns:
            float: True reward.
        """
        if dist_to_goal < EPSILON:
            reward = 100
        else:
            distance_reward = DIST_REWARD_SCALE / (1 + dist_to_goal)
            time_penalty = -TIME_PENALTY_SCALE / (self.width * self.height)
            reward = distance_reward + time_penalty
        return reward

    def _get_linear_reward(self):
        """
        Calculate the linear reward based on the current observation.

        Returns:
            float: Linear reward.
        """
        obs = self._get_observation()
        reward = -np.sum(MAXENT_REW_WEIGHTS * obs**2)
        return reward

    def step(self, action):
        """
        Take a step in the environment.

        Args:
            action (np.array): Action to take.

        Returns:
            tuple: Tuple containing the next observation, reward, done flag, and additional information.
        """
        if not self.solved:
            self.agent_pos += action
            self.agent_pos[0] = np.clip(self.agent_pos[0], self.x_min, self.x_max)
            self.agent_pos[1] = np.clip(self.agent_pos[1], self.y_min, self.y_max)

            dist_to_goal = np.linalg.norm(self.agent_pos - self.goal_state)
            if dist_to_goal < self.epsilon:
                # done = True
                self.solved = True
            else:
                # done = False
                pass

            if self.use_true_reward:
                reward = self._get_true_reward(dist_to_goal)
            else:
                reward = self._get_linear_reward()
        else:
            reward = self._last_reward

        self.current_steps += 1
        if self.current_steps >= self.max_steps:
            done = True
        else:
            done = False
        self._last_reward = reward
        return self._get_observation(), reward, done, {}

    def to_screen_coords(self, position):
        """
        Convert coordinates to screen coordinates.

        Args:
            position (np.array): Coordinates to convert.

        Returns:
            tuple: Converted screen coordinates.
        """
        x = int((position[0] - self.x_min) * self.width / (self.x_max - self.x_min))
        y = int((self.y_max - position[1]) * self.height / (self.y_max - self.y_min))
        return x, y

    def render(self, mode="human"):
        """
        Render the environment using PyGame.

        Args:
            mode (str, optional): Rendering mode. Defaults to "human".
        """
        if not self.render_mode:
            return

        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode(self.window_size)
            pygame.display.set_caption("Path Finding Environment")
            self.clock = pygame.time.Clock()

        self.screen.fill((255, 255, 255))  # White background

        start_px = self.to_screen_coords(self.start_state)
        goal_px = self.to_screen_coords(self.goal_state)

        pygame.draw.circle(self.screen, (0, 0, 200), start_px, 10)  # Start state
        pygame.draw.circle(self.screen, (0, 255, 0), goal_px, 10)  # Goal state
        pygame.draw.circle(
            self.screen, (255, 0, 0, 200), goal_px, int(EPSILON)
        )  # Goal zone

        agent_px = self.to_screen_coords(self.agent_pos)
        pygame.draw.circle(
            self.screen, (0, 0, 0), agent_px, 10
        )  # Agent as a small circle

        # Render step counter at the bottom-right corner
        font = pygame.font.SysFont(None, 24)  # Use default font, size 24
        step_text = f"Step: {self.current_steps:3d}/{self.max_steps:3d}"
        text_surface = font.render(step_text, True, (0, 0, 0))  # Black text
        text_rect = text_surface.get_rect()
        text_rect.bottomright = (self.window_size[0] - 10, self.window_size[1] - 10)  # Margin of 10px
        self.screen.blit(text_surface, text_rect)

        pygame.display.flip()
        self.clock.tick(30)

    def close(self):
        """
        Close the environment.
        """
        if self.screen is not None:
            pygame.quit()
            self.screen = None


# Register the custom environment
gym.envs.registration.register(
    id="CursorPointing-v0",
    entry_point=CursorPointingEnv,
    max_episode_steps=MAX_STEPS,
)