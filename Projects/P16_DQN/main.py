from pathlib import Path
import pandas as pd
from numpy_DQN.train import train, evaluate

def main():
    seeds = [42, 43, 44, 45, 46]
    optimizers = ["SGD", "ADAM"]

    all_train_history = []
    all_eval_history = []
    all_loss_history = []

    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    for optimizer_name in optimizers:
        for seed in seeds:
            print(f"\n[START] Optimizer: {optimizer_name}, Seed: {seed}")

            agent, train_history, eval_history, loss_history = train(
                seed=seed,
                optimizer_name=optimizer_name)
            
            for record in train_history:
                record["seed"] = seed
                record["optimizer"] = optimizer_name

            for record in eval_history:
                record["seed"] = seed
                record["optimizer"] = optimizer_name

            for record in loss_history:
                record["seed"] = seed
                record["optimizer"] = optimizer_name

            all_train_history.extend(train_history)
            all_eval_history.extend(eval_history)
            all_loss_history.extend(loss_history)

            final_rewards = evaluate(agent, num_episodes=10)
            final_mean = sum(final_rewards) / len(final_rewards)

            print(
                f"[FINISH] Optimizer: {optimizer_name}, "
                f"Seed: {seed}, "
                f"Final Mean Reward: {final_mean:.2f}"
            )

            pd.DataFrame(all_train_history).to_csv(
                results_dir / "train.csv", index=False
            )

            pd.DataFrame(all_eval_history).to_csv(
                results_dir / "evaluation.csv", index=False
            )

            pd.DataFrame(all_loss_history).to_csv(
                results_dir / "loss.csv", index=False
            )

    print("\nAll experiments completed.")
    print(f"Results saved to: {results_dir}")


if __name__ == "__main__":
    main()