import numpy as np
import scipy.signal
from gym.spaces import Box, Discrete

import torch
import torch.nn as nn
from torch.distributions.normal import Normal
from torch.distributions.categorical import Categorical


def combined_shape(length, shape=None):
    if shape is None:
        return (length,)
    return (length, shape) if np.isscalar(shape) else (length, *shape)


def mlp(sizes, activation, output_activation=nn.Identity):
    layers = []
    for j in range(len(sizes)-1):
        act = activation if j < len(sizes)-2 else output_activation
        layers += [nn.Linear(sizes[j], sizes[j+1]), act()]
    return nn.Sequential(*layers)


def count_vars(module):
    return sum([np.prod(p.shape) for p in module.parameters()])


def discount_cumsum(x, discount):
    """
    magic from rllab for computing discounted cumulative sums of vectors.

    input: 
        vector x, 
        [x0, 
         x1, 
         x2]

    output:
        [x0 + discount * x1 + discount^2 * x2,  
         x1 + discount * x2,
         x2]
    """
    return scipy.signal.lfilter([1], [1, float(-discount)], x[::-1], axis=0)[::-1]


class Actor(nn.Module):

    def _distribution(self, obs):
        raise NotImplementedError

    def _log_prob_from_distribution(self, pi, act):
        raise NotImplementedError

    def forward(self, obs, act=None):
        # Produce action distributions for given observations, and 
        # optionally compute the log likelihood of given actions under
        # those distributions.
        pi = self._distribution(obs)
        logp_a = None
        if act is not None:
            logp_a = self._log_prob_from_distribution(pi, act)
        return pi, logp_a


class MLPCategoricalActor(Actor):
    
    def __init__(self, obs_dim, act_dim, hidden_sizes, activation):
        super().__init__()
        self.logits_net = mlp([obs_dim] + list(hidden_sizes) + [act_dim], activation)

    def _distribution(self, obs):
        logits = self.logits_net(obs)
        return Categorical(logits=logits)

    def _log_prob_from_distribution(self, pi, act):
        return pi.log_prob(act)


class MLPGaussianActor(Actor):

    def __init__(self, obs_dim, act_dim, hidden_sizes, activation):
        super().__init__()
        log_std = -0.5 * np.ones(act_dim, dtype=np.float32)
        # log_std = 0.5 * np.ones(act_dim, dtype=np.float32)
        self.log_std = torch.nn.Parameter(torch.as_tensor(log_std))
        self.mu_net = mlp([obs_dim] + list(hidden_sizes) + [act_dim], activation)

    def _distribution(self, obs):
        mu = self.mu_net(obs)
        std = torch.exp(self.log_std)
        return Normal(mu, std)

    def _log_prob_from_distribution(self, pi, act):
        return pi.log_prob(act).sum(axis=-1)    # Last axis sum needed for Torch Normal distribution


class MLPCritic(nn.Module):

    def __init__(self, obs_dim, hidden_sizes, activation):
        super().__init__()
        self.v_net = mlp([obs_dim] + list(hidden_sizes) + [1], activation)

    def forward(self, obs):
        return torch.squeeze(self.v_net(obs), -1) # Critical to ensure v has right shape.



class MLPActorCritic(nn.Module):


    def __init__(self, observation_space, action_space, 
                #  hidden_sizes=(64,64,64,64), activation=nn.Tanh):
                 hidden_sizes=(1024,512,512, 512, 512, 64), activation=nn.Tanh):
        super().__init__()

        obs_dim = observation_space.shape[0]
        # policy builder depends on action space
        if isinstance(action_space, Box):
            self.pi = MLPGaussianActor(obs_dim, action_space.shape[0], hidden_sizes, activation)
        elif isinstance(action_space, Discrete):
            self.pi = MLPCategoricalActor(obs_dim, action_space.n, hidden_sizes, activation)

        # build value function
        self.v  = MLPCritic(obs_dim, hidden_sizes, activation)

    def step(self, obs):
        with torch.no_grad():
            pi = self.pi._distribution(obs)
            a = pi.sample()
            logp_a = self.pi._log_prob_from_distribution(pi, a)
            v = self.v(obs)
        return a.numpy(), v.numpy(), logp_a.numpy()

    def act(self, obs):
        return self.step(obs)[0]
    
# class MLPActorCritic(nn.Module):
#     def __init__(self, observation_space, action_space,
#                  hidden_sizes=(64,64), activation=nn.Tanh, log_std_init=-0.5):  # Add log_std_init
#         super().__init__()
#         obs_dim = observation_space.shape[0]
        
#         # policy builder depends on action space
#         if isinstance(action_space, Box):
#             self.pi = MLPTanhGaussianActor(
#                 obs_dim, 
#                 action_space.shape[0], 
#                 hidden_sizes, 
#                 activation,
#                 log_std_init=log_std_init  # Pass to TanhGaussian actor
#             )
#         elif isinstance(action_space, Discrete):
#             self.pi = MLPCategoricalActor(obs_dim, action_space.n, hidden_sizes, activation)
            
#         # build value function
#         self.v = MLPCritic(obs_dim, hidden_sizes, activation)

#     def step(self, obs):
#         with torch.no_grad():
#             pi = self.pi._distribution(obs)
#             a = pi.sample()            
#             # For TanhGaussian, need to apply tanh to the sampled action
#             if isinstance(self.pi, MLPTanhGaussianActor):
#                 a = torch.tanh(a)
#             logp_a = self.pi._log_prob_from_distribution(pi, a)
#             v = self.v(obs)
#         return a.numpy(), v.numpy(), logp_a.numpy()

#     def act(self, obs):
#         return self.step(obs)[0]



class BROILActorCritic(nn.Module):


    def __init__(self, observation_space, action_space, num_rew_fns,
                 hidden_sizes=(64,64), activation=nn.Tanh):
        super().__init__()

        obs_dim = observation_space.shape[0]

        # policy builder depends on action space
        # if isinstance(action_space, Box):
        #     self.pi = MLPGaussianActor(obs_dim, action_space.shape[0], hidden_sizes, activation)
        if isinstance(action_space, Box):
            self.pi = MLPTanhGaussianActor(obs_dim, action_space.shape[0],
                                        hidden_sizes, activation)

        elif isinstance(action_space, Discrete):
            self.pi = MLPCategoricalActor(obs_dim, action_space.n, hidden_sizes, activation)

        # build value function
        self.v  = BROILCritic(obs_dim, hidden_sizes, activation, num_rew_fns)
    

    def step(self, obs):
        with torch.no_grad():
            pi = self.pi._distribution(obs)
            a = pi.sample()
            logp_a = self.pi._log_prob_from_distribution(pi, a)
            v = self.v(obs)

            if (type(v) == list):
                v = torch.from_numpy(np.asarray(v))

        return a.numpy(), v.numpy(), logp_a.numpy()

    def act(self, obs):
        return self.step(obs)[0]


class BROILCritic(nn.Module):

    def __init__(self, obs_dim, hidden_sizes, activation, num_rew_fns):
        super().__init__()
        self.v_nets = nn.ModuleList()
        for i in range(num_rew_fns):
            self.v_nets.append(mlp([obs_dim] + list(hidden_sizes) + [1], activation)) 

    def forward(self, obs):
        vals = []
        for v_net in self.v_nets:
            #v = torch.squeeze(v_net(obs), -1)
            v = v_net(obs)
            vals.append(v)
        val_tensor = torch.stack(vals, dim=1).squeeze()
        return val_tensor

class MLPTanhGaussianActor(Actor):
    """
    A policy that outputs actions in (-1, 1) by applying torch.tanh
    to a Gaussian sample. The log-prob accounts for the tanh transform.

    Usage:
      1. Include this class in your codebase (e.g., in `core.py`).
      2. In your actor-critic class, if action_space is Box, 
         instantiate `self.pi = MLPTanhGaussianActor(...)`
      3. Ensure your .step(...) method does:
           z = pi_dist.sample()
           a = torch.tanh(z)
         and uses `_log_prob_from_distribution` to compute the correct log-prob.
    """

    def __init__(self, obs_dim, act_dim, hidden_sizes, activation=nn.Tanh, log_std_init=-0.5):
        super().__init__()
        # Build MLP for mean
        self.mu_net = mlp([obs_dim] + list(hidden_sizes) + [act_dim], activation)
        # Initialize log_std with specified value
        log_std = log_std_init * torch.ones(act_dim, dtype=torch.float32)
        self.log_std = nn.Parameter(log_std)

    def _distribution(self, obs):
        """
        Returns the underlying Normal distribution for the *pre-tanh* variable z.
        (Actions are actually tanh(z).)
        """
        mu = self.mu_net(obs)             # shape [..., act_dim]
        std = torch.exp(self.log_std)     # shape [act_dim]
        dist = Normal(mu, std)
        return dist

    def _log_prob_from_distribution(self, dist, action_tanh):
        """
        Compute log pi(a|s) where a = tanh(z).
        
        Invert via: z = arctanh(a) = 0.5 * log((1+a)/(1-a)).
        Then do log_prob(z) - sum(log(1 - a^2)) for the Jacobian.
        """
        # Ensure action_tanh is in (-1,1). If it’s exactly ±1, arctanh is undefined
        # We clamp for numerical stability
        eps = 1e-6
        action_tanh = torch.clamp(action_tanh, -1+eps, 1-eps)

        # Invert tanh
        z = 0.5 * torch.log((1 + action_tanh) / (1 - action_tanh))

        # standard Gaussian log-prob of z
        logp_z = dist.log_prob(z).sum(dim=-1)

        # log-Jacobian of tanh transform: sum(log(1 - a^2))
        # Note: we *subtract* the sum(log(1 - a^2)) in final expression,
        # so we do "logp_z - ..." => which is logp_z - sum(log(...)) => logp_z + negative
        # but an equivalent approach is:
        logp_jac = torch.sum(torch.log(1 - action_tanh**2 + 1e-8), dim=-1)

        return logp_z - logp_jac

    def forward(self, obs, act=None):
        """
        Standard spinup-style interface: returns (distribution, logp).
        If act is provided, compute logp of that act under the distribution.
        But here, `act` is assumed to be the *tanh-squashed* action in (-1,1).
        """
        dist = self._distribution(obs)
        logp_a = None
        if act is not None:
            logp_a = self._log_prob_from_distribution(dist, act)
        return dist, logp_a


