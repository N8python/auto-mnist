import argparse
import os
import random
from typing import List, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm.generate import BatchGenerator
from mlx_lm.sample_utils import make_sampler
from mlx_lm.models.qwen3 import ModelArgs, Model

# Tokenization constants must mirror the base model.
LUMINANCE_TOKENS = 32
BOS_TOKEN_ID = LUMINANCE_TOKENS
PAD_TOKEN_ID = LUMINANCE_TOKENS + 1
LABEL_TOKENS = {i: PAD_TOKEN_ID + 1 + i for i in range(10)}
VOCAB_SIZE = LUMINANCE_TOKENS + 2 + 10
SEQ_LEN = 28 * 28 + 2  # BOS + label + pixels
PIXEL_TOKENS = 28 * 28


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "GRPO fine-tuning on MNIST image generation. Each group uses a "
            "random digit label (1-9), rewards 1 if the frozen base model "
            "classifies the generated image as that label via perplexity, and "
            "adds a bonus for low perplexity on the target label."
        )
    )
    parser.add_argument(
        "-c",
        "--checkpoint",
        default="model_final.safetensors",
        help="Checkpoint to initialize the policy (safetensors/npz).",
    )
    parser.add_argument(
        "--reward-checkpoint",
        default=None,
        help="Optional checkpoint for the frozen reward/classifier model. "
        "Defaults to the policy checkpoint.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=200,
        help="Number of GRPO update steps to run.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-6,
        help="AdamW learning rate.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature for rollouts.",
    )
    parser.add_argument(
        "--groups-per-batch",
        type=int,
        default=4,
        help="Number of groups per batch.",
    )
    parser.add_argument(
        "--rollouts-per-group",
        type=int,
        default=8,
        help="Number of rollouts per group.",
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=10,
        help="Save a checkpoint every N steps.",
    )
    parser.add_argument(
        "--output-prefix",
        default="grpo_checkpoints/grpo_policy",
        help="Prefix for saved checkpoints.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducibility.",
    )
    parser.add_argument(
        "--ppl-weight",
        type=float,
        default=0.5,
        help="Weight for the low-perplexity bonus added to the classification reward.",
    )
    return parser.parse_args()


def maybe_seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    try:
        mx.random.seed(seed)  # type: ignore[attr-defined]
    except Exception:
        pass


def build_model() -> Model:
    model_args = ModelArgs(
        model_type="qwen3",
        hidden_size=256,
        num_hidden_layers=8,
        intermediate_size=1024,
        num_attention_heads=8,
        rms_norm_eps=1e-6,
        vocab_size=VOCAB_SIZE,
        tie_word_embeddings=False,
        num_key_value_heads=8,
        max_position_embeddings=2048,
        rope_theta=10000,
        head_dim=256 // 8,
    )
    return Model(model_args)


def load_weights(model: Model, ckpt: str) -> None:
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    model.load_weights(ckpt)
    mx.eval(model.parameters())


def per_label_losses(model: Model, token_batch: np.ndarray) -> mx.array:
    batch = mx.array(token_batch, dtype=mx.int32)
    inputs = batch[:, :-1]
    targets = batch[:, 1:]
    logits = model(inputs)
    token_losses = nn.losses.cross_entropy(logits, targets)
    mask = targets != PAD_TOKEN_ID
    if token_losses.ndim > 1:
        token_losses = token_losses * mask
        seq_losses = token_losses.sum(axis=1)
        counts = mask.sum(axis=1)
    else:
        seq_losses = token_losses * mask
        counts = mask
    mean_losses = seq_losses / mx.maximum(counts, mx.array(1.0))
    mx.eval(mean_losses)
    return mean_losses


def tokens_for_all_labels(pixel_tokens: np.ndarray) -> np.ndarray:
    sequences = [
        np.concatenate([[BOS_TOKEN_ID, LABEL_TOKENS[label]], pixel_tokens])
        for label in range(10)
    ]
    return np.stack(sequences).astype(np.int32)


def classify_reward(
    reward_model: Model, tokens: List[int], target_label: int, ppl_weight: float
) -> Tuple[float, float, float]:
    pixel_tokens = np.array(tokens[2:2 + PIXEL_TOKENS], dtype=np.int32)
    token_batch = tokens_for_all_labels(pixel_tokens)
    losses = np.asarray(per_label_losses(reward_model, token_batch))
    pred_label = int(losses.argmin())
    target_loss = float(losses[target_label])
    class_reward = 1.0 if pred_label == target_label else 0.0
    other_mask = np.ones_like(losses, dtype=bool)
    other_mask[target_label] = False
    others_mean = float(losses[other_mask].mean()) if other_mask.any() else target_loss
    margin = others_mean - target_loss
    ppl_bonus = max(margin, 0.0)  # only reward if target is better than others
    total_reward = class_reward + ppl_weight * ppl_bonus
    return total_reward, class_reward, ppl_bonus


def tokens_to_image(tokens: List[int]) -> np.ndarray:
    pixels = tokens[2 : 2 + PIXEL_TOKENS]
    pixels = np.array(pixels, dtype=np.float32)
    pixels = np.clip(pixels, 0, LUMINANCE_TOKENS - 1)
    return (pixels / (LUMINANCE_TOKENS - 1)).reshape(28, 28)


def save_sample_grid(
    policy_model: Model,
    step: int,
    temperature: float,
    output_dir: str = "grpo_images",
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    rows, cols = 5, 10  # 5x10 grid = 50 samples
    labels_grid = [label for _ in range(rows) for label in range(cols)]
    prompts = [[BOS_TOKEN_ID, LABEL_TOKENS[label]] for label in labels_grid]
    gen = BatchGenerator(policy_model, sampler=make_sampler(temp=temperature, min_p=0.05))
    uids = gen.insert(prompts, PIXEL_TOKENS)

    generated: dict[str, List[int]] = {uid: [] for uid in uids}
    finished: set[str] = set()
    while len(finished) < len(uids):
        responses = gen.next()
        if not responses:
            break
        for response in responses:
            generated[response.uid].append(int(response.token))
            if response.finish_reason in ("stop", "length"):
                finished.add(response.uid)

    images: List[np.ndarray] = []
    for idx, (label, uid) in enumerate(zip(labels_grid, uids)):
        seq = prompts[idx] + generated.get(uid, [])
        seq = seq[:SEQ_LEN]
        if len(seq) < SEQ_LEN:
            seq += [PAD_TOKEN_ID] * (SEQ_LEN - len(seq))
        images.append(tokens_to_image(seq))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.2, rows * 1.2))
    axes_flat = axes.flatten()
    for idx, (ax, img, label) in enumerate(zip(axes_flat, images, labels_grid)):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
        if idx < cols:  # top row titles
            ax.set_title(str(label), fontsize=8)
    plt.tight_layout()
    path = os.path.join(output_dir, f"step_{step:05d}.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def sample_rollouts(
    policy_model: Model, label: int, rollouts: int, temperature: float
) -> List[List[int]]:
    prompt = [BOS_TOKEN_ID, LABEL_TOKENS[label]]
    prompts = [prompt for _ in range(rollouts)]
    gen = BatchGenerator(policy_model, sampler=make_sampler(temp=temperature))
    uids = gen.insert(prompts, PIXEL_TOKENS)
    generated: dict[str, List[int]] = {uid: [] for uid in uids}
    finished: set[str] = set()
    while len(finished) < len(uids):
        responses = gen.next()
        if not responses:
            break
        for response in responses:
            generated[response.uid].append(int(response.token))
            if response.finish_reason in ("stop", "length"):
                finished.add(response.uid)

    tokens: List[List[int]] = []
    for uid in uids:
        seq = prompt + generated.get(uid, [])
        seq = seq[:SEQ_LEN]
        if len(seq) < SEQ_LEN:
            seq += [PAD_TOKEN_ID] * (SEQ_LEN - len(seq))
        tokens.append(seq)
    return tokens


def compute_advantages(
    rewards: List[float], rollouts_per_group: int
) -> Tuple[List[float], List[float]]:
    advantages: List[float] = []
    group_means: List[float] = []
    for i in range(0, len(rewards), rollouts_per_group):
        group_rewards = rewards[i : i + rollouts_per_group]
        mean_r = float(np.mean(group_rewards)) if group_rewards else 0.0
        group_means.append(mean_r)
        advantages.extend([r - mean_r for r in group_rewards])
    return advantages, group_means


def policy_loss(model: Model, token_batch: np.ndarray, advantages: np.ndarray) -> mx.array:
    batch = mx.array(token_batch, dtype=mx.int32)
    adv = mx.array(advantages, dtype=mx.float32)
    inputs = batch[:, :-1]
    targets = batch[:, 1:]
    logits = model(inputs)
    log_probs = nn.log_softmax(logits, axis=-1)
    selected = mx.take_along_axis(log_probs, targets[..., None], axis=-1).squeeze(-1)

    positions = mx.arange(targets.shape[1])[None, :]
    mask = targets != PAD_TOKEN_ID
    mask = mask * (positions >= 1)  # drop label token from the policy gradient
    masked_log_probs = selected * mask
    lengths = mask.sum(axis=1).astype(mx.float32)
    norm = mx.maximum(lengths, mx.array(1.0))
    log_prob_per_seq = masked_log_probs.sum(axis=1) / norm

    loss = -(log_prob_per_seq * adv).mean()
    return loss


def save_checkpoint(model: Model, prefix: str, step: int) -> str:
    path = f"{prefix}_step_{step}.safetensors"
    adapter_weights = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(path, adapter_weights)
    return path


def main() -> None:
    args = parse_args()
    maybe_seed(args.seed)

    # Load policy and reward models separately so the reward head never drifts.
    policy_model = build_model()
    load_weights(policy_model, args.checkpoint)
    reward_model = build_model()
    load_weights(reward_model, args.reward_checkpoint or args.checkpoint)

    optimizer = optim.AdamW(learning_rate=args.lr)
    loss_and_grad = nn.value_and_grad(policy_model, policy_loss)
    # Save an initial batch of images before training.
    save_sample_grid(
        policy_model,
        step=0,
        temperature=args.temperature,
        output_dir="grpo_images",
    )
    for step in range(1, args.steps + 1):
        mx.clear_cache()
        batch_tokens: List[List[int]] = []
        rewards: List[float] = []
        cls_rewards: List[float] = []
        ppl_bonuses: List[float] = []
        labels: List[int] = []

        for _ in range(args.groups_per_batch):
            label = random.randint(1, 9)
            labels.append(label)
            rollouts = sample_rollouts(
                policy_model,
                label=label,
                rollouts=args.rollouts_per_group,
                temperature=args.temperature,
            )
            for seq in rollouts:
                batch_tokens.append(seq)
                total_r, cls_r, ppl_b = classify_reward(
                    reward_model, seq, label, ppl_weight=args.ppl_weight
                )
                rewards.append(total_r)
                cls_rewards.append(cls_r)
                ppl_bonuses.append(ppl_b)

        advantages, group_means = compute_advantages(rewards, args.rollouts_per_group)
        token_array = np.array(batch_tokens, dtype=np.int32)
        adv_array = np.array(advantages, dtype=np.float32)

        loss, grads = loss_and_grad(policy_model, token_array, adv_array)
        mx.eval(loss)
        optimizer.update(policy_model, grads)

        avg_reward = float(np.mean(rewards)) if rewards else 0.0
        avg_cls = float(np.mean(cls_rewards)) if cls_rewards else 0.0
        avg_ppl_bonus = float(np.mean(ppl_bonuses)) if ppl_bonuses else 0.0
        print(
            f"step {step}/{args.steps}: loss={loss.item():.4f}, "
            f"avg_reward={avg_reward:.3f} (cls={avg_cls:.3f}, ppl_bonus={avg_ppl_bonus:.3f}), "
            f"group_means={[round(m, 3) for m in group_means]}, labels={labels}"
        )

        if step % 10 == 0:
            save_sample_grid(
                policy_model,
                step=step,
                temperature=args.temperature,
                output_dir="grpo_images",
            )

        if args.save_interval > 0 and (step % args.save_interval == 0 or step == args.steps):
            path = save_checkpoint(policy_model, args.output_prefix, step)
            print(f"Saved checkpoint to {path}")


if __name__ == "__main__":
    main()
