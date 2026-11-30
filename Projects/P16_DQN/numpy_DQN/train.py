import gymnasium as gym
import numpy as np
from numpy_DQN.agent import DQNAgent

def train(seed=42, optimizer_name="SGD"):
    env = gym.make("CartPole-v1")
    agent = DQNAgent(seed=seed,
                     optimizer_name=optimizer_name)

    total_timesteps = 50000
    eval_frequency = 5000

    train_history = []
    eval_history = []
    loss_history = []

    epsilon_start = 1.0
    epsilon_end = 0.05
    epsilon_decay_steps = 10000

    batch_size = 32
    learning_starts = 1000
    train_frequency = 1
    target_update_frequency = 500

    #global_step: executed times of env.step(), update_step: executed times of agent.learn()
    global_step = 0
    update_step = 0

    episode = 0

    while global_step < total_timesteps:

        episode += 1
        episode_reward = 0

        if episode == 1:
            state, info = env.reset(seed=seed)

        else:
            state, info = env.reset()

        done = False

        while not done and global_step < total_timesteps:
            epsilon = max(epsilon_end,
                          epsilon_start - (epsilon_start - epsilon_end) * global_step / epsilon_decay_steps)
            action = agent.select_action(state, epsilon=epsilon)

            next_state, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            agent.store_transition(state, action, reward, next_state, terminated, truncated)

            global_step += 1

            if (len(agent.replay_buffer) >= learning_starts and global_step % train_frequency == 0):
                loss = agent.learn(batch_size)

                if not np.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {global_step}: {loss}")

                update_step += 1

                loss_history.append({
                    "global_step": global_step, 
                    "update_step": update_step,
                    "loss": float(loss)
                    })

                if update_step % target_update_frequency == 0:
                    agent.update_target()

            done = terminated or truncated

            state = next_state

            if global_step % eval_frequency == 0:
                eval_rewards = evaluate(agent, num_episodes=10)
                eval_mean = sum(eval_rewards) / len(eval_rewards)

                eval_history.append({
                    "global_step": global_step,
                    "update_step": update_step,
                    "mean_reward": eval_mean,
                    "min_reward": min(eval_rewards),
                    "max_reward": max(eval_rewards)
                })

                print(
                    f"[Evaluation] Step = {global_step}, "
                    f"Mean Reward = {eval_mean:.2f}"
                )

        if done:
            train_history.append({
                "episode": episode,
                "global_step": global_step,
                "reward": episode_reward,
                "epsilon": epsilon,
                "update_step": update_step
            })

    env.close()
    return agent, train_history, eval_history, loss_history

def evaluate(agent: DQNAgent, num_episodes=10, seed=1000):
    env = gym.make("CartPole-v1")
    episode_rewards = []

    for episode in range(num_episodes):
        episode_reward = 0
        
        state, info = env.reset(seed=seed+episode)
        done = False

        while not done:
            action = agent.select_action(state, epsilon=0.0)
            next_state, reward, terminated, truncated, info = env.step(action)

            episode_reward += reward

            done = terminated or truncated

            state = next_state

        episode_rewards.append(episode_reward)

    env.close()
    return episode_rewards
