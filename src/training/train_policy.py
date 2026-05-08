import argparse
from pathlib import Path

import torch
from torch import optim

from src.data.speech_commands import CLASS_NAMES, SpeechCommandsDataModule
from src.models.agents import MultiAgentSystem
from src.models.policy import ExitPolicy, policy_observation, reinforce_loss
from src.utils.seed import set_seed


def main():
    parser = argparse.ArgumentParser(description="Optional lightweight REINFORCE controller.")
    parser.add_argument("--agents", default="outputs/checkpoints/agents.pt")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-limit", type=int, default=2000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="outputs/checkpoints/policy.pt")
    args = parser.parse_args()

    set_seed()
    dm = SpeechCommandsDataModule(batch_size=args.batch_size, train_limit=args.train_limit, val_limit=500)
    dm.setup()
    agents = MultiAgentSystem(num_classes=len(CLASS_NAMES)).to(args.device)
    agents.load_state_dict(torch.load(args.agents, map_location=args.device)["model"])
    agents.eval()
    policy = ExitPolicy().to(args.device)
    opt = optim.AdamW(policy.parameters(), lr=1e-3)

    for epoch in range(1, args.epochs + 1):
        losses = []
        for batch in dm.train_dataloader():
            labels = batch["label"].to(args.device)
            inputs = {view: batch[view].to(args.device) for view in agents.views}
            with torch.no_grad():
                outputs = agents(inputs)
                logits = outputs["logmel"][0]
            obs = policy_observation(logits, exit_depth=1).to(args.device)
            action_dist = torch.distributions.Categorical(logits=policy(obs))
            actions = action_dist.sample()
            final_logits = torch.where(actions[:, None] == 0, logits, outputs["logmel"][-1])
            correct = (final_logits.argmax(-1) == labels).float()
            compute_cost = torch.where(actions == 0, torch.ones_like(correct), torch.full_like(correct, 3.0))
            rewards = correct - 0.02 * compute_cost
            loss = reinforce_loss(action_dist.log_prob(actions), rewards)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(f"epoch={epoch} reinforce_loss={sum(losses) / len(losses):.4f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": policy.state_dict()}, args.out)


if __name__ == "__main__":
    main()
