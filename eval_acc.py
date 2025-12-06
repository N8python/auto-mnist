import argparse
import os
from typing import Optional, Tuple

import numpy as np

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten
from mlx_lm.models.qwen3 import ModelArgs, Model

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional dependency
    tqdm = lambda x, **kwargs: x


# Tokenization constants must mirror training.
LUMINANCE_TOKENS = 32
BOS_TOKEN_ID = LUMINANCE_TOKENS
PAD_TOKEN_ID = LUMINANCE_TOKENS + 1
LABEL_TOKENS = {i: PAD_TOKEN_ID + 1 + i for i in range(10)}
VOCAB_SIZE = LUMINANCE_TOKENS + 2 + 10  # luminance + BOS + PAD + labels
SEQ_LEN = 28 * 28 + 2  # BOS + label + pixels
PIXEL_TOKENS = 28 * 28

DEFAULT_CHECKPOINTS = [
    "model_final.safetensors"
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate MNIST accuracy by picking the label with the lowest "
            "per-token perplexity."
        )
    )
    parser.add_argument(
        "-c",
        "--checkpoint",
        default=None,
        help="Path to a saved checkpoint (safetensors/npz). "
        "If omitted, the script tries common filenames in the current directory.",
    )
    parser.add_argument(
        "-d",
        "--data",
        default="mnist_test.npz",
        help="Path to an npz file containing 'images' and 'labels'.",
    )
    parser.add_argument(
        "-n",
        "--limit",
        type=int,
        default=None,
        help="Optionally limit evaluation to the first N samples for a quick check.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the tqdm progress bar.",
    )
    return parser.parse_args()


def resolve_checkpoint(path_arg: Optional[str]) -> str:
    if path_arg:
        if not os.path.isfile(path_arg):
            raise FileNotFoundError(f"Checkpoint not found: {path_arg}")
        return path_arg
    for candidate in DEFAULT_CHECKPOINTS:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        "No checkpoint found. Provide --checkpoint or place a checkpoint in the cwd."
    )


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


def load_checkpoint(model: Model, ckpt_path: str) -> None:
    #weights = mx.load(ckpt_path)
    #model.update(tree_unflatten(list(weights.items())))
    model.load_weights(ckpt_path)
    # Force materialization to catch shape errors early.
    mx.eval(model.parameters())


def load_dataset(path: str) -> Tuple[np.ndarray, np.ndarray]:
    data = np.load(path)
    images = data["images"].astype(np.float32) / 255.0
    labels = data["labels"]
    return images, labels


def image_to_tokens(image: np.ndarray) -> np.ndarray:
    pixels = np.clip(image.flatten(), 0.0, 1.0)
    return (pixels * (LUMINANCE_TOKENS - 1)).round().astype(np.int32)


def tokens_for_all_labels(pixel_tokens: np.ndarray) -> np.ndarray:
    sequences = [
        np.concatenate([[BOS_TOKEN_ID, LABEL_TOKENS[label]], pixel_tokens])
        for label in range(10)
    ]
    return np.stack(sequences).astype(np.int32)


def per_label_losses(model: Model, token_batch: np.ndarray) -> mx.array:
    batch = mx.array(token_batch, dtype=mx.int32)
    inputs = batch[:, :-1]
    targets = batch[:, 1:]
    logits = model(inputs)
    token_losses = nn.losses.cross_entropy(logits, targets)
    # Sum over token positions to get a sequence loss per candidate label.
    if token_losses.ndim > 1:
        seq_losses = token_losses.sum(axis=tuple(range(1, token_losses.ndim)))
    else:
        seq_losses = token_losses
    mx.eval(seq_losses)
    return seq_losses


def evaluate(
    model: Model,
    images: np.ndarray,
    labels: np.ndarray,
    limit: Optional[int],
    show_progress: bool,
) -> Tuple[int, int]:
    total = len(images) if limit is None else min(limit, len(images))
    correct = 0
    iterator = range(total)
    if show_progress:
        iterator = tqdm(iterator, desc="eval")

    for idx in iterator:
        mx.clear_cache()
        pixel_tokens = image_to_tokens(images[idx])
        token_batch = tokens_for_all_labels(pixel_tokens)
        losses = np.asarray(per_label_losses(model, token_batch))
        pred_label = int(losses.argmin())
        if pred_label == int(labels[idx]):
            correct += 1

    return correct, total


def main() -> None:
    args = parse_args()
    ckpt_path = resolve_checkpoint(args.checkpoint)
    images, labels = load_dataset(args.data)
    model = build_model()
    load_checkpoint(model, ckpt_path)
    correct, total = evaluate(
        model=model,
        images=images,
        labels=labels,
        limit=args.limit,
        show_progress=not args.no_progress,
    )
    accuracy = (correct / total) * 100 if total > 0 else 0.0
    print(f"Accuracy: {accuracy:.2f}% ({correct}/{total}) using {ckpt_path}")


if __name__ == "__main__":
    main()
