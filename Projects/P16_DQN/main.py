from numpy_DQN.train import train, evaluate

def main():
    agent, train_rewards, eval_history, loss_history = train()

    eval_rewards = evaluate(agent, num_episodes=10)

    print(f"\nFinal Evaluation Rewards: {eval_rewards}")
    print(f"Final Evaluation Mean: {sum(eval_rewards) / len(eval_rewards):.2f}")

    print(f"Completed Training Episodes: {len(train_rewards)}")
    print(f"Gradient Updates: {len(loss_history)}")
    print(f"Evaluation Checkpoints: {eval_history}")


if __name__ == "__main__":
    main()