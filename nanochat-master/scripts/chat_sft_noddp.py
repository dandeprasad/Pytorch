"""Small, single-process SFT example using the nanochat base checkpoint."""

import os

# Set this before importing nanochat.gpt, which imports the attention backend.
os.environ["NANOCHAT_FORCE_SDPA"] = "1"

import argparse
import math
import re
import sys
from pathlib import Path

import torch

# nanochat logs Unicode symbols; PowerShell may otherwise use an incompatible code page.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

# nanochat's optimizer has torch.compile wrappers; keep them on the eager path.
torch._dynamo.config.disable = True

# Allow launching this script when the VS Code workspace is the parent directory.
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from nanochat.checkpoint_manager import (
    load_model,
    load_optimizer_state,
    save_checkpoint,
)
from nanochat.common import get_base_dir
from tasks.smoltalk import SmolTalk


def parse_args():
    parser = argparse.ArgumentParser(description="Minimal single-GPU SFT on SmolTalk")
    parser.add_argument("--model-tag", default="rtx3060-12layer-ratio12")
    parser.add_argument("--model-step", type=int, default=100000)
    parser.add_argument("--device-type", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--num-iterations", type=int, default=20, help="target total optimizer steps")
    parser.add_argument("--lr-scale", type=float, default=0.1)
    parser.add_argument("--output-tag", default=None)
    parser.add_argument("--resume", action="store_true", help="resume the latest complete checkpoint for output-tag")
    parser.add_argument("--save-every", type=int, default=1000, help="save a resumable checkpoint every N steps")
    parser.add_argument("--keep-checkpoints", type=int, default=2, help="number of recent checkpoints to retain")
    parser.add_argument("--eval-every", type=int, default=1000, help="evaluate on held-out examples every N steps; 0 disables periodic evaluation")
    parser.add_argument("--eval-examples", type=int, default=16, help="number of held-out conversations per evaluation")
    parser.add_argument("--log-every", type=int, default=10, help="print training loss every N steps")
    return parser.parse_args()


def checkpoint_steps(checkpoint_dir):
    if not os.path.isdir(checkpoint_dir):
        return []
    steps = []
    for filename in os.listdir(checkpoint_dir):
        match = re.fullmatch(r"model_(\d+)\.pt", filename)
        if match:
            step = int(match.group(1))
            required_files = (
                f"meta_{step:06d}.json",
                f"optim_{step:06d}_rank0.pt",
            )
            if all(os.path.isfile(os.path.join(checkpoint_dir, name)) for name in required_files):
                steps.append(step)
    return sorted(steps)


def main():
    args = parse_args()
    if args.num_iterations < 1:
        raise ValueError("--num-iterations must be at least 1")
    if args.save_every < 1 or args.keep_checkpoints < 1 or args.eval_examples < 1 or args.log_every < 1:
        raise ValueError("save-every, keep-checkpoints, eval-examples, and log-every must be positive")
    if args.eval_every < 0:
        raise ValueError("--eval-every must be 0 or greater")
    if args.device_type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but this Python environment cannot access CUDA")

    torch.manual_seed(1337)
    if args.device_type == "cuda":
        torch.cuda.manual_seed_all(1337)
        torch.cuda.set_device(0)
    device = torch.device(args.device_type)
    output_tag = args.output_tag or f"{args.model_tag}-noddp-resumable"
    checkpoint_dir = os.path.join(get_base_dir(), "chatsft_checkpoints", output_tag)
    start_step = 0
    cursor = 0

    if args.resume:
        available_steps = checkpoint_steps(checkpoint_dir)
        if not available_steps:
            raise FileNotFoundError(f"No complete resumable checkpoints found in {checkpoint_dir}")
        start_step = available_steps[-1]
        model, tokenizer, run_meta = load_model(
            "sft", device, phase="train", model_tag=output_tag, step=start_step
        )
        training_state = run_meta.get("training_state")
        if training_state is None or "cursor" not in training_state:
            raise ValueError("This checkpoint lacks resumable training state; use a new --output-tag")
        saved_config = run_meta.get("training_config", {})
        cursor = int(training_state["cursor"])
        max_seq_len = args.max_seq_len or saved_config.get("max_seq_len")
        if max_seq_len is None:
            raise ValueError("Checkpoint is missing max_seq_len; use a new --output-tag")
        if args.max_seq_len is not None and args.max_seq_len != saved_config.get("max_seq_len"):
            raise ValueError("--max-seq-len must match the value used by the saved run")
        if args.lr_scale != saved_config.get("lr_scale"):
            raise ValueError("--lr-scale must match the value used by the saved run")
        optimizer_config = run_meta["optimizer_config"]
        base_checkpoint = run_meta["base_checkpoint"]
    else:
        has_existing_model = os.path.isdir(checkpoint_dir) and any(
            re.fullmatch(r"model_\d+\.pt", filename)
            for filename in os.listdir(checkpoint_dir)
        )
        if has_existing_model:
            raise FileExistsError(
                f"Checkpoints already exist in {checkpoint_dir}; choose a new --output-tag or use --resume"
            )
        model, tokenizer, base_meta = load_model(
            "base",
            device,
            phase="train",
            model_tag=args.model_tag,
            step=args.model_step,
        )
        max_seq_len = args.max_seq_len or model.config.sequence_len
        optimizer_config = base_meta.get("user_config", {})
        base_checkpoint = {
            "model_tag": args.model_tag,
            "step": args.model_step,
            "meta_step": base_meta.get("step"),
        }

    if not 1 <= max_seq_len <= model.config.sequence_len:
        raise ValueError(
            f"max-seq-len must be between 1 and {model.config.sequence_len}"
        )
    if start_step >= args.num_iterations:
        raise ValueError(
            f"Checkpoint is already at step {start_step}; set --num-iterations to a larger total"
        )

    print(
        f"Loaded {'SFT' if args.resume else 'base'} checkpoint: "
        f"{output_tag if args.resume else args.model_tag} step "
        f"{start_step if args.resume else args.model_step}"
    )
    print(f"Device: {device}; attention: PyTorch SDPA; optimizer: nanochat Muon/AdamW (eager)")
    print(f"Training on SmolTalk to step {args.num_iterations}, sequence length {max_seq_len}")

    train_dataset = SmolTalk(split="train")
    val_dataset = SmolTalk(split="test")
    if len(train_dataset) == 0:
        raise RuntimeError("SmolTalk training dataset is empty")
    if cursor >= len(train_dataset):
        raise ValueError("Saved data cursor is outside the current training dataset")

    bos_token = tokenizer.get_bos_token_id()

    def make_example(conversation):
        token_ids, loss_mask = tokenizer.render_conversation(
            conversation, max_tokens=max_seq_len + 1
        )
        if len(token_ids) < 2:
            return None

        # Shift by one: each input token predicts the token immediately after it.
        inputs = token_ids[:-1]
        targets = [
            token if is_supervised else -1
            for token, is_supervised in zip(token_ids[1:], loss_mask[1:])
        ]
        supervised_tokens = sum(target != -1 for target in targets)
        if supervised_tokens == 0:
            return None

        # Pad to the configured sequence length; padding is ignored by the loss.
        padding = max_seq_len - len(inputs)
        inputs.extend([bos_token] * padding)
        targets.extend([-1] * padding)
        input_tensor = torch.tensor([inputs], dtype=torch.int32, device=device)
        target_tensor = torch.tensor([targets], dtype=torch.int64, device=device)
        return input_tensor, target_tensor, supervised_tokens

    def next_batch():
        nonlocal cursor
        # Skip examples whose truncated sequence contains no assistant targets.
        for _ in range(len(train_dataset)):
            conversation = train_dataset[cursor]
            cursor = (cursor + 1) % len(train_dataset)
            example = make_example(conversation)
            if example is not None:
                return example

        raise RuntimeError(
            "Could not find a conversation with supervised assistant tokens "
            "within one pass through SmolTalk"
        )

    def evaluate():
        model.eval()
        weighted_loss = 0.0
        token_count = 0
        evaluated_examples = 0
        with torch.no_grad():
            for index in range(len(val_dataset)):
                example = make_example(val_dataset[index])
                if example is None:
                    continue
                inputs, targets, supervised_tokens = example
                loss = model(inputs, targets)
                if not math.isfinite(loss.item()):
                    raise FloatingPointError("Validation loss is non-finite")
                weighted_loss += loss.item() * supervised_tokens
                token_count += supervised_tokens
                evaluated_examples += 1
                if evaluated_examples >= args.eval_examples:
                    break
        model.train()
        if token_count == 0:
            raise RuntimeError("No supervised assistant tokens found in validation examples")
        return weighted_loss / token_count, evaluated_examples

    # Reuse the base model's optimizer settings, then reduce learning rates for this demo.
    optimizer = model.setup_optimizer(
        unembedding_lr=optimizer_config.get("unembedding_lr", 0.004),
        embedding_lr=optimizer_config.get("embedding_lr", 0.2),
        matrix_lr=optimizer_config.get("matrix_lr", 0.02),
        weight_decay=0.0,
        scalar_lr=optimizer_config.get("scalar_lr", 0.5),
    )
    for group in optimizer.param_groups:
        group["lr"] *= args.lr_scale

    if args.resume:
        optimizer_state = load_optimizer_state(
            "sft", device, rank=0, model_tag=output_tag, step=start_step
        )
        if optimizer_state is None:
            raise FileNotFoundError(f"Optimizer state missing for step {start_step} in {checkpoint_dir}")
        optimizer.load_state_dict(optimizer_state)

    def save_training_checkpoint(step):
        save_checkpoint(
            checkpoint_dir,
            step,
            model.state_dict(),
            optimizer.state_dict(),
            {
                "step": step,
                "model_config": {
                    "sequence_len": model.config.sequence_len,
                    "vocab_size": model.config.vocab_size,
                    "n_layer": model.config.n_layer,
                    "n_head": model.config.n_head,
                    "n_kv_head": model.config.n_kv_head,
                    "n_embd": model.config.n_embd,
                    "window_pattern": model.config.window_pattern,
                },
                "user_config": vars(args),
                "training_config": {
                    "max_seq_len": max_seq_len,
                    "lr_scale": args.lr_scale,
                },
                "training_state": {"cursor": cursor},
                "optimizer_config": optimizer_config,
                "base_checkpoint": base_checkpoint,
            },
            rank=0,
        )

        # Keep disk use bounded while preserving the newest resumable checkpoints.
        old_steps = checkpoint_steps(checkpoint_dir)[:-args.keep_checkpoints]
        for old_step in old_steps:
            for filename in (
                f"model_{old_step:06d}.pt",
                f"meta_{old_step:06d}.json",
                f"optim_{old_step:06d}_rank0.pt",
            ):
                os.remove(os.path.join(checkpoint_dir, filename))

    model.train()
    for step in range(start_step + 1, args.num_iterations + 1):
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

        if step % args.log_every == 0 or step == args.num_iterations:
            print(
                f"step {step:06d}/{args.num_iterations} | "
                f"train loss {loss.item():.6f} | supervised tokens {supervised_tokens}"
            )

        should_evaluate = (
            (args.eval_every > 0 and step % args.eval_every == 0)
            or step == args.num_iterations
        )
        if should_evaluate:
            val_loss, evaluated_examples = evaluate()
            print(
                f"step {step:06d} | validation loss {val_loss:.6f} "
                f"({evaluated_examples} conversations)"
            )

        if step % args.save_every == 0 or step == args.num_iterations:
            save_training_checkpoint(step)
            print(f"Saved resumable checkpoint at step {step} to {checkpoint_dir}")

    print(f"Training finished at step {args.num_iterations}")


if __name__ == "__main__":
    main()