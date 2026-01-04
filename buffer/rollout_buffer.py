# buffer/rollout_buffer.py

"""
The goal is that When an Agent performs the sarsa, State Action, reward and next state We need to Store that. 
We have Episodes that gets terminated by failure, Success or truncation. We call this as a roll out we have mutiple roll outs
and we can call this as the 1`

"""


import torch
import numpy as np
from dataclasses import dataclass, field
from typing import List


@dataclass
class RollOutBuffer: 

    """

    Simple onpolicy buffer

    Simple on-policy buffer.
    
    On-policy means:
    - Collect data with current policy
    - Use it once for update
    - Discard and collect fresh data
    
    This is what REINFORCE and PPO use.
    (DQN uses a replay buffer - different pattern)

    """


    observations: List[np.ndarray] = field(default_factory=list)
    actions: List[int] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    log_probs: list[float] = field(default_factory=list)
    dones: List[bool] = field(default_factory=list)


    #computed after episodes complete

    returns: List[float] = field(default_factory=list)


    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        log_prob: float,
        done: bool
    ):
        """

        Add a single step of experience to the buffer
        called at each step during data collection
        
        """

        self.observations.append(obs)
        self.actions.append(action)
        self.rewards.append(reward)
        self.log_probs.append(log_prob)
        self.dones.append(done)

    def compute_returns(self, gamma: float):

        """
        Compute the returns for each step.

        Args:
            gamma: Discount factor (0.99 typical)

        Return at time t:
            G_t = r_t + γ*r_(t+1) + γ²*r_(t+2) + ... + γ^(T-t)*r_T

        Computed backwards:
            G_T = r_T
            G_(T-1) = r_(t-1) + γ*G_T
            G_(T-2) = r_(t-2) + γ*G_(T-1)
        """

        self.returns = []
        running_return = 0.0

        for reward, done in zip(reversed(self.rewards), reversed(self.dones)):
            if done: 
                running_return = 0.0
            running_return = reward + gamma * running_return
            self.returns.insert(0, running_return)

    
    def get_batch(self, device: str = "cpu") -> dict:

        """

        Retrurn All Experiences as tensors

        this is what the learning algorithm consumes

        Args: 
         device: "Cpu" or "cuda"

        Returns: 
            Dictionary with tensors of obs, actions, returns, logprobs, advanatges

        """

        obs_tensor = torch.FloatTensor(np.array(self.observations)).to(device)
        actions_tensor = torch.LongTensor(self.actions).to(device)
        returns_tensor = torch.FloatTensor(self.returns).to(device)
        log_probs_tensor = torch.FloatTensor(self.log_probs).to(device)


        advantage_tensor = returns_tensor - returns_tensor.mean()

        advantage_tensor = (advantage_tensor - advantage_tensor.mean()) / (advantage_tensor.std() + 1e-8)

        return {
            "observations": obs_tensor,
            "actions": actions_tensor,
            "returns": returns_tensor,
            "log_probs_old": log_probs_tensor,
            "advantages": advantage_tensor
        }

    def clear(self):
        """
        Rest Buffer after policy update
        On-Policy Learning: old Data is state after update
        So we discarded and collected fresh data 
        """

        self.observations.clear()
        self.actions.clear()
        self.rewards.clear()
        self.log_probs.clear()
        self.dones.clear()
        self.returns.clear()

    def __len__(self):
        return len(self.observations)


if __name__ == "__main__":
    print("Testing Rollout Buffer")
    print("-" * 50)
    
    buffer = RollOutBuffer()
    
    # Simulate one episode: 5 steps, then done
    print("Adding experiences from episode 1 (5 steps):")
    fake_obs = np.array([0.1, 0.2, 0.3, 0.4])
    for step in range(5):
        buffer.add(
            obs=fake_obs + step * 0.01,
            action=step % 2,
            reward=1.0,
            log_prob=-0.5,
            done=(step == 4)  # Last step is done
        )
        print(f"  Step {step}: reward=1.0, done={step == 4}")
    
    # Simulate another episode: 3 steps
    print("\nAdding experiences from episode 2 (3 steps):")
    for step in range(3):
        buffer.add(
            obs=fake_obs + step * 0.02,
            action=step % 2,
            reward=1.0,
            log_prob=-0.6,
            done=(step == 2)
        )
        print(f"  Step {step}: reward=1.0, done={step == 2}")
    
    print(f"\nBuffer size: {len(buffer)}")
    
    # Compute returns
    print("\nComputing returns (gamma=0.99):")
    buffer.compute_returns(gamma=0.99)
    
    print("\nReturns for each step:")
    print("  Episode 1:")
    for i in range(5):
        print(f"    Step {i}: return={buffer.returns[i]:.4f}")
    print("  Episode 2:")
    for i in range(3):
        print(f"    Step {i}: return={buffer.returns[5+i]:.4f}")
    
    # Get batch
    print("\nGetting batch:")
    batch = buffer.get_batch(device="cpu")
    for key, value in batch.items():
        print(f"  {key}: shape={value.shape}")
    
    # Clear
    buffer.clear()
    print(f"\nAfter clear: buffer size = {len(buffer)}")
    
    print("\n✓ Rollout buffer working correctly!")


