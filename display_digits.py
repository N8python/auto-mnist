import argparse
import base64
import os
import threading
import tkinter as tk
from tkinter import ttk
from typing import List

import numpy as np

import mlx.core as mx
from mlx_lm.generate import BatchGenerator
from mlx_lm.sample_utils import make_sampler
from mlx_lm.models.qwen3 import ModelArgs, Model

try:
    from PIL import Image, ImageTk
except ImportError:
    Image = None
    ImageTk = None

# Tokenization constants shared with training/eval.
LUMINANCE_TOKENS = 32
BOS_TOKEN_ID = LUMINANCE_TOKENS
PAD_TOKEN_ID = LUMINANCE_TOKENS + 1
LABEL_TOKENS = {i: PAD_TOKEN_ID + 1 + i for i in range(10)}
VOCAB_SIZE = LUMINANCE_TOKENS + 2 + 10
SEQ_LEN = 28 * 28 + 2
PIXEL_TOKENS = 28 * 28

GRID_ROWS = 5
GRID_COLS = 10
STREAM_INTERVAL_MS = 30
BG_COLOR = "#2f2f2f"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Display MNIST generations with a temperature slider.")
    parser.add_argument(
        "-c",
        "--checkpoint",
        required=True,
        help="Checkpoint to load (safetensors/npz).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Initial sampling temperature.",
    )
    return parser.parse_args()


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


def tokens_to_image(tokens: List[int]) -> np.ndarray:
    pixels = tokens[2 : 2 + PIXEL_TOKENS]
    if len(pixels) < PIXEL_TOKENS:
        pixels = pixels + [0] * (PIXEL_TOKENS - len(pixels))
    else:
        pixels = pixels[:PIXEL_TOKENS]
    pixels_arr = np.array(pixels, dtype=np.float32)
    pixels_arr[pixels_arr == PAD_TOKEN_ID] = 0  # show PAD as black while streaming
    pixels = np.clip(pixels_arr, 0, LUMINANCE_TOKENS - 1)
    return (pixels / (LUMINANCE_TOKENS - 1)).reshape(28, 28)


def assemble_grid(images: List[np.ndarray]) -> np.ndarray:
    grid = np.zeros((GRID_ROWS * 28, GRID_COLS * 28), dtype=np.float32)
    for idx, img in enumerate(images):
        r = idx // GRID_COLS
        c = idx % GRID_COLS
        grid[r * 28 : (r + 1) * 28, c * 28 : (c + 1) * 28] = img
    return grid


def grid_to_photo(grid: np.ndarray, root: tk.Tk) -> "tk.PhotoImage":
    img_uint8 = (np.clip(grid, 0, 1) * 255).astype(np.uint8)
    h, w = img_uint8.shape
    if Image is not None and ImageTk is not None:
        pil_img = Image.fromarray(img_uint8, mode="L")
        return ImageTk.PhotoImage(pil_img, master=root)

    header = f"P5\n{w} {h}\n255\n".encode("ascii")
    raw = header + img_uint8.tobytes()
    b64 = base64.b64encode(raw)
    return tk.PhotoImage(data=b64, master=root, format="PGM")


class DigitDisplayApp:
    def __init__(self, root: tk.Tk, model: Model, initial_temp: float) -> None:
        self.root = root
        self.model = model
        self.temperature = tk.DoubleVar(value=initial_temp)
        self.image_label = None
        self.status_var = tk.StringVar(value="Ready")
        self.labels_grid = [label for _ in range(GRID_ROWS) for label in range(GRID_COLS)]
        self._regen_after_id: str | None = None
        self._poll_after_id: str | None = None
        self._state_lock = threading.Lock()
        self._stream_state: dict | None = None
        self._stop_event: threading.Event | None = None
        self._worker: threading.Thread | None = None
        self._resize_after_id: str | None = None
        self._latest_grid: np.ndarray | None = None
        self._build_ui()
        self.generate_grid()

    def _build_ui(self) -> None:
        self.root.title("MNIST Generator (GRPO)")
        self.root.configure(bg=BG_COLOR)
        top = tk.Frame(self.root, bg=BG_COLOR, padx=10, pady=10)
        top.pack(fill="both", expand=True)

        controls = ttk.Frame(top)
        controls.pack(fill="x", pady=(0, 10))

        ttk.Label(controls, text="Temperature").pack(side="left")
        scale = ttk.Scale(
            controls,
            from_=0.1,
            to=2.0,
            orient="horizontal",
            variable=self.temperature,
            command=self._on_temp_change,
        )
        scale.pack(side="left", fill="x", expand=True, padx=10)

        regen_btn = ttk.Button(controls, text="Regenerate", command=self.generate_grid)
        regen_btn.pack(side="left")

        self.status_label = ttk.Label(top, textvariable=self.status_var, anchor="w")
        self.status_label.pack(fill="x", pady=(0, 6))

        self.image_label = tk.Label(top, background=BG_COLOR, bd=0, highlightthickness=0)
        self.image_label.pack(fill="both", expand=True)

        self.root.bind("<Configure>", self._on_resize)

    def _on_temp_change(self, _event: str | None) -> None:
        # Debounce rapid slider updates.
        if self._regen_after_id:
            self.root.after_cancel(self._regen_after_id)
        self._regen_after_id = self.root.after(200, self.generate_grid)

    def generate_grid(self) -> None:
        # Cancel any pending slider regen debounce.
        if self._regen_after_id:
            self.root.after_cancel(self._regen_after_id)
            self._regen_after_id = None
        self._stop_worker()

        temp = self.temperature.get()
        self.status_var.set(f"Generating at T={temp:.2f} ...")
        self.root.update_idletasks()
        mx.clear_cache()

        prompts = [[BOS_TOKEN_ID, LABEL_TOKENS[label]] for label in self.labels_grid]
        state = {
            "prompts": prompts,
            "uids": None,
            "generated": {},
            "finished": set(),
            "dirty": False,
        }
        self._stream_state = state
        self._stop_event = threading.Event()
        self._worker = threading.Thread(
            target=self._run_generator,
            args=(temp, prompts, state, self._stop_event),
            daemon=True,
        )
        self._worker.start()
        self._schedule_poll()

    def _stop_worker(self) -> None:
        if self._poll_after_id:
            self.root.after_cancel(self._poll_after_id)
            self._poll_after_id = None
        if self._stop_event:
            self._stop_event.set()
            self._stop_event = None
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=0.1)
        self._worker = None
        self._stream_state = None

    def _run_generator(
        self,
        temp: float,
        prompts: List[List[int]],
        state: dict,
        stop_event: threading.Event,
    ) -> None:
        gen = BatchGenerator(
            self.model,
            sampler=make_sampler(temp=temp, min_p=0.05),
            prefill_batch_size=len(prompts),
            completion_batch_size=len(prompts),
        )
        uids = gen.insert(prompts, PIXEL_TOKENS)
        with self._state_lock:
            state["uids"] = uids
            state["generated"] = {uid: [] for uid in uids}
            state["dirty"] = True

        while not stop_event.is_set():
            responses = gen.next()
            if not responses:
                continue
            with self._state_lock:
                for response in responses:
                    state["generated"][response.uid].append(int(response.token))
                    if response.finish_reason in ("stop", "length"):
                        state["finished"].add(response.uid)
                state["dirty"] = True
                if len(state["finished"]) == len(state["uids"]):
                    break

    def _schedule_poll(self) -> None:
        self._poll_after_id = self.root.after(STREAM_INTERVAL_MS, self._poll_updates)

    def _poll_updates(self) -> None:
        if not self._stream_state:
            return
        with self._state_lock:
            state = self._stream_state
            dirty = state.get("dirty", False)
            uids = state.get("uids")
            finished = bool(uids) and len(state["finished"]) == len(uids)
            if dirty:
                state["dirty"] = False
                prompts = list(state["prompts"])
                generated = {k: list(v) for k, v in state["generated"].items()}
            else:
                prompts = None
                generated = None

        if dirty and uids and prompts is not None and generated is not None:
            self._render_stream(prompts, uids, generated)

        if finished:
            self.status_var.set(f"Done (T={self.temperature.get():.2f})")
            self._poll_after_id = None
            return

        self._schedule_poll()

    def _render_stream(
        self,
        prompts: List[List[int]],
        uids: List[str],
        generated: dict,
    ) -> None:
        images: List[np.ndarray] = []
        for idx, uid in enumerate(uids):
            seq = prompts[idx] + generated.get(uid, [])
            seq = seq[:SEQ_LEN]
            if len(seq) < SEQ_LEN:
                seq += [PAD_TOKEN_ID] * (SEQ_LEN - len(seq))
            images.append(tokens_to_image(seq))

        grid = assemble_grid(images)
        self._latest_grid = grid
        self._render_photo(grid)
        self.root.update_idletasks()

    def _on_resize(self, _event: tk.Event) -> None:
        if self._resize_after_id:
            self.root.after_cancel(self._resize_after_id)
        self._resize_after_id = self.root.after(100, self._apply_resize)

    def _apply_resize(self) -> None:
        self._resize_after_id = None
        if self._latest_grid is not None:
            self._render_photo(self._latest_grid)

    def _render_photo(self, grid: np.ndarray) -> None:
        target_w = max(self.root.winfo_width() - 20, 100)
        scale = target_w / grid.shape[1] if grid.shape[1] > 0 else 1.0
        if Image is not None and ImageTk is not None and scale != 1.0:
            h = int(grid.shape[0] * scale)
            w = int(grid.shape[1] * scale)
            img_uint8 = (np.clip(grid, 0, 1) * 255).astype(np.uint8)
            pil_img = Image.fromarray(img_uint8, mode="L").resize((w, h), Image.BILINEAR)
            photo = ImageTk.PhotoImage(pil_img, master=self.root)
        else:
            photo = grid_to_photo(grid, self.root)
        self.image_label.configure(image=photo, background=BG_COLOR)
        self.image_label.image = photo  # keep ref


def main() -> None:
    args = parse_args()
    model = build_model()
    load_weights(model, args.checkpoint)

    root = tk.Tk()
    _ = DigitDisplayApp(root, model=model, initial_temp=args.temperature)
    root.mainloop()


if __name__ == "__main__":
    main()
