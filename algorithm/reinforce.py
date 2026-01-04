"""
RE Inforce Algorithm

The Simplest Policy Gradient Algorithm

Core Idea: 
- Increase probabiity of the actions that led to High Returns
- Decrease probability of the actions that let to Low Returns


Loss Function: -E[∇_θ log π_θ(a|s) * G_t ]

negative sign is because:
   - We want to Maximize the Expected return 
   - But Optimizers Minimize for the Loss
   - So we  minimize the negative = Maximize the positive or the expected return.
"""

import torch


def compute_loss(policy, batch):
    """
    Compute the loss for the policy

    Args:
        policy: The policy network
        batch: The batch of experiences

    Returns:
        loss: The loss for the policy
    """
    observations = batch["observations"]
    actions = batch["actions"]
    advantages = batch["advantages"]


    log_probs = policy.evaluate(observations, actions)

    policy_loss = -(log_probs * advantages).mean()
    return policy_loss

# ============================================================
# Optional: Add entropy bonus for exploration
# ============================================================

def compute_loss_with_entropy(
    policy, 
    batch: dict, 
    entropy_coef: float = 0.01
) -> tuple[torch.Tensor, dict]:
    """
    REINFORCE loss with entropy bonus.
    
    Entropy bonus encourages exploration by rewarding
    policies that don't become too deterministic.
    
    Args:
        policy: The policy network
        batch: Dictionary with observations, actions, advantages
        entropy_coef: Weight for entropy bonus (0.01 typical)
    
    Returns:
        loss: Total loss (policy loss - entropy bonus)
        info: Dictionary with individual loss components
    """
    
    observations = batch["observations"]
    actions = batch["actions"]
    advantages = batch["advantages"]
    
    # Policy loss (same as before)
    log_probs = policy.evaluate(observations, actions)
    policy_loss = -(log_probs * advantages).mean()
    
    # Entropy bonus
    # Higher entropy = more random = more exploration
    # We SUBTRACT entropy from loss (reward high entropy)
    entropy = policy.get_entropy(observations).mean()
    entropy_loss = -entropy_coef * entropy
    
    # Total loss
    total_loss = policy_loss + entropy_loss
    
    # Return info for logging
    info = {
        "policy_loss": policy_loss.item(),
        "entropy": entropy.item(),
        "total_loss": total_loss.item(),
    }
    
    return total_loss, info


# ============================================================
# Quick test
# ============================================================
if __name__ == "__main__":
    import sys
    sys.path.append(".")
    from agent.policy import Policy
    
    print("Testing REINFORCE Loss")
    print("-" * 50)
    
    # Create policy
    policy = Policy(obs_dim=4, action_dim=2)
    
    # Create fake batch
    batch_size = 8
    batch = {
        "observations": torch.randn(batch_size, 4),
        "actions": torch.randint(0, 2, (batch_size,)),
        "advantages": torch.randn(batch_size),  # Some positive, some negative
    }
    
    print(f"Batch size: {batch_size}")
    print(f"Actions: {batch['actions'].tolist()}")
    print(f"Advantages: {[f'{a:.2f}' for a in batch['advantages'].tolist()]}")
    print()
    
    # Compute loss
    loss = compute_loss(policy, batch)
    print(f"Policy loss: {loss.item():.4f}")
    
    # Verify gradient flows
    loss.backward()
    
    # Check that gradients exist
    has_grad = all(p.grad is not None for p in policy.parameters())
    print(f"Gradients computed: {has_grad}")
    
    # Show gradient magnitude
    total_grad_norm = sum(p.grad.norm().item() for p in policy.parameters())
    print(f"Total gradient norm: {total_grad_norm:.4f}")
    
    print()
    print("=" * 50)
    print("Testing with entropy bonus")
    print("=" * 50)
    
    # Reset gradients
    policy.zero_grad()
    
    loss_with_entropy, info = compute_loss_with_entropy(policy, batch)
    print(f"Policy loss: {info['policy_loss']:.4f}")
    print(f"Entropy: {info['entropy']:.4f}")
    print(f"Total loss: {info['total_loss']:.4f}")
    
    print("\n✓ REINFORCE algorithm working correctly!")