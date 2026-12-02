"""Backup of the original simple, single-process SmolTalk SFT trainer.

This version intentionally has no validation or resume support and saves only
after all requested iterations complete.
"""

import os

# Set this before importing nanochat.gpt, which imports the attention backend.
os.environ["NANOCHAT_FORCE_SDPA"] = "1"

import argparse
import math
import sys
from pathlib import Path

import torch

# nanochat logs Unicode symbols; PowerShell may otherwise use an incompatible code page.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

# Keep nanochat's torch.compile-wrapped optimizer functions on the eager path.
torch._dynamo.config.disable = True

# Allow launching this script when the VS Code workspace is the parent directory.
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from nanochat.checkpoint_manager import load_model, save_checkpoint
from nanochat.common import get_base_dir
from tasks.smoltalk import SmolTalk


def parse_args():
    parser = argparse.ArgumentParser(description="Simple single-GPU SFT on SmolTalk")
    parser.add_argument("--model-tag", default="rtx3060-12layer-ratio12")
    parser.add_argument("--model-step", type=int, default=100000)
    parser.add_argument("--device-type", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--num-iterations", type=int, default=20)
    parser.add_argument("--lr-scale", type=float, default=0.1)
    parser.add_argument("--output-tag", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_iterations < 1:
        raise ValueError("--num-iterations must be at least 1")
    if args.device_type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but this Python environment cannot access CUDA")

    torch.manual_seed(1337)
    if args.device_type == "cuda":
        torch.cuda.manual_seed_all(1337)
        torch.cuda.set_device(0)
    device = torch.device(args.device_type)

    model, tokenizer, base_meta = load_model(
        "base",
        device,
        phase="train",
        model_tag=args.model_tag,
        step=args.model_step,
    )
    max_seq_len = args.max_seq_len or model.config.sequence_len
    if not 1 <= max_seq_len <= model.config.sequence_len:
        raise ValueError(
            f"max-seq-len must be between 1 and {model.config.sequence_len}"
        )

    print(f"Loaded base checkpoint: {args.model_tag} step {args.model_step}")
    print(f"Device: {device}; attention: PyTorch SDPA; optimizer: nanochat Muon/AdamW (eager)")
    print(f"Training on SmolTalk for {args.num_iterations} steps, sequence length {max_seq_len}")

    dataset = SmolTalk(split="train")
    if len(dataset) == 0:
        raise RuntimeError("SmolTalk training dataset is empty")

    bos_token = tokenizer.get_bos_token_id()
    cursor = 0

    def next_batch():
        nonlocal cursor
        for _ in range(len(dataset)):
            conversation = dataset[cursor]
            cursor = (cursor + 1) % len(dataset)
            token_ids, loss_mask = tokenizer.render_conversation(
                conversation, max_tokens=max_seq_len + 1
            )
            if len(token_ids) < 2:
                continue

            # Shift tokens so each input position predicts the following token.
            inputs = token_ids[:-1]
            targets = [
                token if is_supervised else -1
                for token, is_supervised in zip(token_ids[1:], loss_mask[1:])
            ]
            supervised_tokens = sum(target != -1 for target in targets)
            if supervised_tokens == 0:
                continue

            padding = max_seq_len - len(inputs)
            inputs.extend([bos_token] * padding)
            targets.extend([-1] * padding)
            input_tensor = torch.tensor([inputs], dtype=torch.int32, device=device)
            target_tensor = torch.tensor([targets], dtype=torch.int64, device=device)
            return input_tensor, target_tensor, supervised_tokens

        raise RuntimeError(
            "Could not find a conversation with supervised assistant tokens "
            "within one pass through SmolTalk"
        )

    pretrained_config = base_meta.get("user_config", {})
    optimizer = model.setup_optimizer(
        unembedding_lr=pretrained_config.get("unembedding_lr", 0.004),
        embedding_lr=pretrained_config.get("embedding_lr", 0.2),
        matrix_lr=pretrained_config.get("matrix_lr", 0.02),
        weight_decay=0.0,
        scalar_lr=pretrained_config.get("scalar_lr", 0.5),
    )
    for group in optimizer.param_groups:
        group["lr"] *= args.lr_scale
    model.train()

    for step in range(1, args.num_iterations + 1):
        inputs, targets, supervised_tokens = next_batch()
        optimizer.zero_grad(set_to_none=True)
        loss = model(inputs, targets)
        if not math.isfinite(loss.item()):
            raise FloatingPointError(
                f"Non-finite loss at step {step}; supervised tokens={supervised_tokens}"
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0, error_if_nonfinite=True
        )
        optimizer.step()
        print(
            f"step {step:04d}/{args.num_iterations} | "
            f"loss {loss.item():.6f} | supervised tokens {supervised_tokens}"
        )

    # Use a separate tag so this backup cannot overwrite the resumable trainer's output.
    output_tag = args.output_tag or f"{args.model_tag}-noddp-backup"
    checkpoint_dir = os.path.join(
        get_base_dir(), "chatsft_checkpoints", output_tag
    )
    model_config = {
        "sequence_len": model.config.sequence_len,
        "vocab_size": model.config.vocab_size,
        "n_layer": model.config.n_layer,
        "n_head": model.config.n_head,
        "n_kv_head": model.config.n_kv_head,
        "n_embd": model.config.n_embd,
        "window_pattern": model.config.window_pattern,
    }
    save_checkpoint(
        checkpoint_dir,
        args.num_iterations,
        model.state_dict(),
        optimizer_data=None,
        meta_data={
            "step": args.num_iterations,
            "model_config": model_config,
            "user_config": vars(args),
            "base_checkpoint": {
                "model_tag": args.model_tag,
                "step": args.model_step,
                "meta_step": base_meta.get("step"),
            },
        },
    )
    print(f"Saved SFT model to {checkpoint_dir}")


if __name__ == "__main__":
    main()