"""
RL Training Loop for the Cart Pole Environment
----------------------------------------------

This is the Orchestrator. It coordinates All the Entities: 
 - Environment: Where the Agent acts
 - Policy: Decision for Experiences
 - Buffer: Storage the Experience
 - Algorithm: How to learn from Experiences
"""


import gymnasium as gym
import torch
import numpy as np
from dataclasses import dataclass

from agent.policy import Policy
from buffer.rollout_buffer import RollOutBuffer
from algorithm.reinforce import compute_loss

@dataclass
class Config:
    # Environment
    env_name: str = "CartPole-v1"

    # training loop
    num_iterations: int = 1000
    episodes_per_interaction: int = 10
    max_steps_per_episode: int = 500

    # learning
    gamma: float = 0.99
    learning_rate: float = 1e-3

    # logging
    log_interval: int = 10

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"



def collect_episode(env, policy, buffer, max_steps, device):
    """
    Run one Complete Episoder and Store the Experience
     This is the inner loop - Agent interacts with the environment untill the 
     eposde is over


     returns:
     total_reward: Sum of rewards in the episode
     episode_length: Numbe of Steps taken
    """

    obs, info = env.reset()
    done = False
    total_reward = 0
    step = 0

    while not done and step < max_steps:
        obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)

        # Policy Decides the action
        action, log_prob = policy.sample(obs_tensor)

        # Environment responds with next state, reward
        next_obs, reward, terminated, truncated, info = env.step(action.item())
        done = terminated or truncated

        buffer.add(
            obs=obs,
            action= action.item(),
            reward=reward,
            log_prob=log_prob.item(),
            done = done
        )

        obs = next_obs
        total_reward += reward
        step += 1

    return total_reward, step



def train(config: Config):

    """

     Main Training Loop

     Structure: 
     1- collect Gather Experience by Running Episodes
     2. Compute: Calculate the returns and Advantages
     3: imporve policy using the Gradient Descent
     4: Log: Track Progress

     

    """

    print(f" Training on {config.device}")
    print(f"Enviornment: { config.env_name}")
    print("-" * 50)

    env = gym.make(config.env_name)

    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    print(f"observation dimension: {obs_dim}")
    print(f"Action Dimension: {action_dim}")

    policy = Policy(obs_dim = obs_dim, action_dim = action_dim).to(config.device)

    buffer = RollOutBuffer()

    optimizer = torch.optim.Adam(policy.parameters(), lr = config.learning_rate)

    all_rewards = []

    for iteration in range(config.num_iterations):

        iteration_rewards = []
        iteration_lengths = []

        for episode in range(config.episodes_per_interaction):
            episode_reward, episode_length = collect_episode(
                env=env,
                policy=policy,
                buffer=buffer,
                max_steps=config.max_steps_per_episode,
                device=config.device
            )

            iteration_rewards.append(episode_reward)
            iteration_lengths.append(episode_length)
        
        buffer.compute_returns(gamma=config.gamma)

        batch = buffer.get_batch(device=config.device)

        loss = compute_loss(policy, batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        buffer.clear()

        mean_reward = np.mean(iteration_rewards)
        mean_length = np.mean(iteration_lengths)
        all_rewards.append(mean_reward)


        if (iteration + 1) % config.log_interval == 0:
            print(
                f"Iteration {iteration + 1:4d} | "
                f"Mean Reward: {mean_reward:6.1f} | "
                f"Mean Length: {mean_length:5.1f} | "
                f"Loss: {loss.item():.4f}"
            )

        if mean_reward >= 475:
            print(f"\nSolved at iteration {iteration + 1}!")
            break

    env.close()
    return policy, all_rewards


def watch_trained_agent(policy, num_episodes=3):
    """Watch the trained agent play"""
    import time
    
    env = gym.make("CartPole-v1", render_mode="human")
    
    for episode in range(num_episodes):
        obs, _ = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            
            # Use trained policy
            with torch.no_grad():
                action, _ = policy.sample(obs_tensor)
            
            obs, reward, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated
            total_reward += reward
            
            time.sleep(0.02)  # Slow down for viewing
        
        print(f"Episode {episode + 1}: Reward = {total_reward}")
    
    env.close()


if __name__ == "__main__":
    config = Config()
    trained_policy, rewards = train(config)
    print(f"\nTraining complete. Final average reward: {np.mean(rewards[-10:]):.1f}")

    #   Uncomment to watch:
    print("\nWatching trained agent...")
    watch_trained_agent(trained_policy)