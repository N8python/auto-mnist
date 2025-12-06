import numpy as np
import json
import os
import random
import time
from mlx_lm.generate import BatchGenerator
from mlx_lm.tuner.utils import print_trainable_parameters
from mlx_lm.sample_utils import make_sampler
try:
    from PIL import Image
except ImportError:
    Image = None

x_train = np.load("mnist_train.npz")["images"] / 255.0
x_test = np.load("mnist_test.npz")["images"] / 255.0
y_train = np.load("mnist_train.npz")["labels"]
y_test = np.load("mnist_test.npz")["labels"]

LUMINANCE_TOKENS = 32
BOS_TOKEN_ID = LUMINANCE_TOKENS
PAD_TOKEN_ID = LUMINANCE_TOKENS + 1
LABEL_TOKENS = {i: PAD_TOKEN_ID + 1 + i for i in range(10)}
VOCAB_SIZE = LUMINANCE_TOKENS + 2 + 10  # luminance + BOS + PAD + labels
SEQ_LEN = 28 * 28 + 1 + 1  # BOS + label + pixels
PIXEL_TOKENS = 28 * 28
IMAGE_SAVE_INTERVAL = 100
IMAGE_ROOT = "images"

def tokenize_image(image, label):
    # Clip to [0, 1] and map to [0, LUMINANCE_TOKENS-1]
    # This gives us tokens 0 through 31 for luminance values
    pixels = np.clip(image.flatten(), 0, 1)
    pixel_tokens = (pixels * (LUMINANCE_TOKENS - 1)).round().astype(int).tolist()
    tokens = [BOS_TOKEN_ID, LABEL_TOKENS[label]] + pixel_tokens
    return tokens

def detokenize_image(tokens):
    assert tokens[0] == BOS_TOKEN_ID
    label_token = tokens[1]
    label = label_token - (PAD_TOKEN_ID + 1)
    luminance_tokens = tokens[2:]
    # Reverse the mapping: divide by (LUMINANCE_TOKENS - 1) to get back to [0, 1]
    image = np.array(luminance_tokens) / (LUMINANCE_TOKENS - 1)
    image = image
    return image, label

def save_image(image_array, path, use_pil=True):
    image_uint8 = (np.clip(image_array.reshape(28, 28), 0, 1) * 255).astype(np.uint8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if use_pil and Image is not None:
        Image.fromarray(image_uint8, mode="L").save(path)
    else:
        header = f"P5\n{image_uint8.shape[1]} {image_uint8.shape[0]}\n255\n"
        with open(path, "wb") as f:
            f.write(header.encode("ascii"))
            f.write(image_uint8.tobytes())

def generate_and_save_images(model, epoch, step, output_root=IMAGE_ROOT):
    step_dir = os.path.join(output_root, f"epoch_{epoch}", f"images_step_{step}")
    use_pil = Image is not None
    file_ext = "png" if use_pil else "pgm"
    prompts = [[BOS_TOKEN_ID, LABEL_TOKENS[label]] for label in range(10)]
    gen = BatchGenerator(model, sampler=make_sampler(temp=1.0))
    uids = gen.insert(prompts, PIXEL_TOKENS)

    generated = {uid: [] for uid in uids}
    finished = set()
    while len(finished) < len(uids):
        responses = gen.next()
        if not responses:
            break
        for response in responses:
            generated[response.uid].append(int(response.token))
            if response.finish_reason in ("stop", "length"):
                finished.add(response.uid)

    for label, uid in zip(range(10), uids):
        tokens = prompts[label] + generated.get(uid, [])
        if len(tokens) < SEQ_LEN:
            tokens += [PAD_TOKEN_ID] * (SEQ_LEN - len(tokens))
        else:
            tokens = tokens[:SEQ_LEN]
        image, _ = detokenize_image(tokens)
        file_path = os.path.join(step_dir, f"label_{label}.{file_ext}")
        save_image(image, file_path, use_pil=use_pil)

# Tokenize the datasets
train_tokens = [tokenize_image(x_train[i], y_train[i]) for i in range(len(x_train))]
test_tokens = [tokenize_image(x_test[i], y_test[i]) for i in range(len(x_test))]


import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import wandb
from mlx.utils import tree_flatten
from mlx_lm.models.qwen3 import ModelArgs, Model
from tqdm import tqdm

def loss_fn(model, toks):
    targets = toks[:, 1:]
    inputs = toks[:, :-1]
    logits = model(inputs)
    loss = nn.losses.cross_entropy(logits, targets) * (targets != PAD_TOKEN_ID)
    tok_count = (targets != PAD_TOKEN_ID).sum()
    loss = loss.sum() / tok_count
    return loss, tok_count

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

model = Model(model_args)
print_trainable_parameters(model)

loss_and_grad_fn = nn.value_and_grad(model, loss_fn)
LR = 1e-4
MUON_LR = 1e-2
BATCH_SIZE = 16
EPOCHS = 2

train_example_count = len(train_tokens)
STEPS_PER_EPOCH = train_example_count // BATCH_SIZE
TOTAL_TRAIN_STEPS = STEPS_PER_EPOCH * EPOCHS
WARMUP = 10
linear = optim.linear_schedule(0, LR, steps=WARMUP)
cosine_steps = max(TOTAL_TRAIN_STEPS - WARMUP, 1)
cosine = optim.cosine_decay(LR, cosine_steps, LR * 0.1)
lr_schedule = optim.join_schedules([linear, cosine], [WARMUP])
muon_linear = optim.linear_schedule(0, MUON_LR, steps=WARMUP)
muon_cosine = optim.cosine_decay(MUON_LR, cosine_steps, MUON_LR * 0.1)
muon_schedule = optim.join_schedules([muon_linear, muon_cosine], [WARMUP])

def criteria(path, weight):
    is_good_for_adamw = weight.ndim != 2 or "embed" in path or "lm_head" in path
    return is_good_for_adamw


optimizer = optim.MultiOptimizer(
    [optim.AdamW(learning_rate=lr_schedule), optim.Muon(learning_rate=muon_schedule, weight_decay=0.0)],
    [criteria],
)

VAL_INTERVAL = 500
VAL_SAMPLES = 1000
SAVE_INTERVAL = 1000
for epoch in range(EPOCHS):
    print(f"Starting epoch {epoch+1}/{EPOCHS}")
    random.shuffle(train_tokens)
    pbar = tqdm(range(STEPS_PER_EPOCH), desc=f"Epoch {epoch+1}")
    for step in pbar:
        step_start = time.time()
        batch_indices = train_tokens[step * BATCH_SIZE : (step + 1) * BATCH_SIZE]
        mx.clear_cache()
        batch_array = mx.array(batch_indices, dtype=mx.int32)
        (loss, tok_count), grads = loss_and_grad_fn(model, batch_array)
        mx.eval(loss)
        mx.eval(tok_count)
        optimizer.update(model, grads)
        elapsed = time.time() - step_start
        tokens_per_sec = round(tok_count.item() / elapsed) if elapsed > 0 else 0
        postfix = {"train_loss": f"{loss.item():.4f}", "tps": f"{tokens_per_sec/1000:.1f}K"}
        pbar.set_postfix(postfix)
        if (step + 1) % VAL_INTERVAL == 0:
            val_losses = []
            val_tok_counts = []
            val_sample = random.sample(test_tokens, VAL_SAMPLES)
            for i in range(0, VAL_SAMPLES, BATCH_SIZE):
                batch_indices = val_sample[i : i + BATCH_SIZE]
                batch_array = mx.array(batch_indices, dtype=mx.int32)
                val_loss, val_tok_count = loss_fn(model, batch_array)
                mx.eval(val_loss)
                mx.eval(val_tok_count)
                val_losses.append(val_loss.item() * val_tok_count.item())
                val_tok_counts.append(val_tok_count.item())
            total_val_loss = sum(val_losses) / sum(val_tok_counts)
            print(f"\nValidation Loss at epoch {epoch+1}, step {step+1}: {total_val_loss:.4f}\n")
        if (step + 1) % IMAGE_SAVE_INTERVAL == 0:
            generate_and_save_images(model, epoch + 1, step + 1, output_root=IMAGE_ROOT)
        if (step + 1) % SAVE_INTERVAL == 0:
            checkpoint_path = f"model_epoch_{epoch+1}_step_{step+1}"
            adapter_weights = dict(tree_flatten(model.trainable_parameters()))
            mx.save_safetensors(checkpoint_path, adapter_weights)

# Final save
checkpoint_path = f"model_final"
adapter_weights = dict(tree_flatten(model.trainable_parameters()))
mx.save_safetensors(checkpoint_path, adapter_weights)
