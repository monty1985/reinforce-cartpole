"""
Policy Network
----------------

The brain of the Agent. Maps Observation to the action probabilities

key: responsibilities: 
1. forward(obs) -> logits (raw network output)
2. sample(obs) -> (action, log_prob) - used during data collection 
3. evaluvate(obs, action) -> log prob - used during the policy update
"""

import torch
import torch.nn as nn
from torch.distributions import Categorical

class Policy(nn.Module):

    """

    Simple MLP policy for the discrete action spaces

    Architecture: 
    obs(4) -> Linear - > ReLU - > Linear -> ReLU -> Linear -> logits (2)
    Logits are converted to probabilities using the softmax
    then we sample from the distribution
    """


    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 128):

        """

        obs_dim: Dimension of the observation space (CartPole: 4)
        action_dim: Number of discrete actions (Cartpole: 2)
        hidden_dim: Size of the hidden layers

        """

        super().__init__()
        self.network = nn.Sequential(

            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

        self.action_dim = action_dim
        self.act_dim = action_dim

    def forward(self, obs: torch.Tensor):
        """
        Forward pass through the network

        args: observation (obs), Shape (Batch_Size, obs_dim)

        Returns:
            logits: Raw network output, shape (batch_size, act dim)
        """
        return self.network(obs)

    def get_distribution(self, obs: torch.Tensor):
        
        logits = self.forward(obs)
        return Categorical(logits=logits)

    def sample(self, obs: torch.Tensor):
        dist = self.get_distribution(obs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:

        dist = self.get_distribution(obs)
        return dist.log_prob(action)

    def get_entropy(self, obs: torch.Tensor) -> torch.Tensor:

        dist = self.get_distribution(obs)
        return dist.entropy()


if __name__ == "__main__":
    print("Testing Policy Network")

    print("-" * 40)

    # Create a Polciy
    policy = Policy(obs_dim=4, action_dim=2)
    print(f"Policy architecture : \n {policy}")
    print()

    # Test With Dummy Observation (Single)

    obs_single = torch.randn(1, 4)
    print(f"Single observation shape: {obs_single.shape}")

    action, log_prob = policy.sample(obs_single)
    print(f"Sampled action: {action.item()}")
    print(f"Log probability: {log_prob.item():.4f}")
    print(f"Probability: {torch.exp(log_prob).item():.4f}")
    print()

    # test with batch of observations

    obs_batch = torch.randn(8, 4)
    print(f"Batch observation shape: {obs_batch.shape}")

    actions, log_probs = policy.sample(obs_batch)  
    print(f"Sampled actions: {actions.tolist()}")
    print(f"Log probs: {[f'{lp:.3f}' for lp in log_probs.tolist()]}")
    print()

        # Test evaluate
    log_probs_eval = policy.evaluate(obs_batch, actions)
    print(f"Evaluated log probs (should match): {[f'{lp:.3f}' for lp in log_probs_eval.tolist()]}")
    print()
    
    # Test entropy
    entropy = policy.get_entropy(obs_batch)
    print(f"Entropy: {entropy.mean().item():.4f}")
    print("(Max entropy for 2 actions = ln(2) ≈ 0.693)")
    
    print("\n✓ Policy network working correctly!")

