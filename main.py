import hashlib
import os

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image
from segment_anything import SamPredictor, sam_model_registry
from ultralytics import YOLO

# ---------- Config ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_TYPE = "vit_h"  # "vit_b" is much faster; change the checkpoint below too
SAM_CHECKPOINT = os.path.join(BASE_DIR, "sam_vit_h_4b8939.pth")

YOLO_WEIGHTS = "yolo12s.pt"  # s/m are plenty for detection; x is slow
TARGET_CLASSES = {0}  # COCO ids to detect. {0} = person, None = every class
MAX_SIDE = 1280  # inference runs on a downscaled copy; output stays full-res

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_HALF = DEVICE == "cuda"
print(f"Using device: {DEVICE}")

if not os.path.isfile(SAM_CHECKPOINT):
    raise FileNotFoundError(f"SAM checkpoint not found at {SAM_CHECKPOINT}.")

# ---------- Load models ONCE ----------
yolo_model = YOLO(YOLO_WEIGHTS)
sam = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
sam.to(device=DEVICE)
predictor = SamPredictor(sam)
_embedded_key = None  # which image the predictor currently holds


def ensure_embedding(state):
    """SAM's expensive step is encoding the image. Do it once per image."""
    global _embedded_key
    if _embedded_key != state["key"]:
        predictor.set_image(state["small"])
        _embedded_key = state["key"]


def draw_boxes(small, boxes, choices, selected):
    out = small.copy()
    for box, name in zip(boxes, choices):
        on = name in selected
        color = (0, 220, 0) if on else (160, 160, 160)
        x1, y1, x2, y2 = box
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3 if on else 2)
        num = name.split(":")[0]
        cv2.rectangle(out, (x1, y1), (x1 + 34, y1 + 28), color, -1)
        cv2.putText(out, num, (x1 + 6, y1 + 21), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 0), 2)
    return out


# ---------- Step 1: detect ----------
def detect(input_image):
    if input_image is None:
        raise gr.Error("Please upload an image first.")

    orig = np.array(input_image.convert("RGB"))
    h, w = orig.shape[:2]
    scale = min(1.0, MAX_SIDE / max(h, w))
    small = (
        cv2.resize(orig, (int(w * scale), int(h * scale)),
                   interpolation=cv2.INTER_AREA)
        if scale < 1.0 else orig
    )

    results = yolo_model(small, verbose=False, half=USE_HALF)
    found = []
    for b in results[0].boxes:
        cls = int(b.cls[0].item())
        if TARGET_CLASSES is not None and cls not in TARGET_CLASSES:
            continue
        found.append((list(map(int, b.xyxy[0].tolist())), yolo_model.names[cls]))
    if not found:
        raise gr.Error("Nothing detected in the image!")

    found.sort(key=lambda f: f[0][0])  # number left to right
    boxes = [f[0] for f in found]
    choices = [f"{i + 1}: {f[1]}" for i, f in enumerate(found)]

    state = {
        "orig": orig,
        "small": small,
        "boxes": boxes,
        "choices": choices,
        "key": hashlib.md5(small.tobytes()).hexdigest(),
    }
    ensure_embedding(state)

    selected = choices[:1]
    preview = draw_boxes(small, boxes, choices, selected)
    return preview, gr.CheckboxGroup(choices=choices, value=selected), state


# ---------- Selection helpers ----------
def redraw(selected, state):
    if not state:
        return None
    return draw_boxes(state["small"], state["boxes"], state["choices"], selected)


def toggle_on_click(selected, state, evt: gr.SelectData):
    """Click the preview to toggle the smallest box under the cursor."""
    if not state:
        return selected
    x, y = evt.index
    hits = [
        (i, (b[2] - b[0]) * (b[3] - b[1]))
        for i, b in enumerate(state["boxes"])
        if b[0] <= x <= b[2] and b[1] <= y <= b[3]
    ]
    if not hits:
        return selected
    name = state["choices"][min(hits, key=lambda t: t[1])[0]]
    selected = list(selected or [])
    if name in selected:
        selected.remove(name)
    else:
        selected.append(name)
    return selected


# ---------- Step 2: cut out ----------
def cut_out(selected, mode, state):
    if not state:
        raise gr.Error("Click 'Detect objects' first.")
    if not selected:
        raise gr.Error("Select at least one object.")

    ensure_embedding(state)  # no-op unless another image was encoded since
    small_h, small_w = state["small"].shape[:2]
    union = np.zeros((small_h, small_w), dtype=bool)
    for name in selected:
        i = int(name.split(":")[0]) - 1
        masks, _, _ = predictor.predict(
            box=np.array(state["boxes"][i]), multimask_output=False
        )
        union |= masks[0]

    orig = state["orig"]
    H, W = orig.shape[:2]
    if (W, H) != (small_w, small_h):
        union = cv2.resize(union.astype(np.float32), (W, H),
                           interpolation=cv2.INTER_LINEAR) > 0.5

    keep = union if mode.startswith("Keep") else ~union
    rgba = cv2.cvtColor(orig, cv2.COLOR_RGB2RGBA)
    rgba[~keep] = (0, 0, 0, 0)

    result = Image.fromarray(rgba)
    os.makedirs(os.path.join(BASE_DIR, "output"), exist_ok=True)
    result.save(os.path.join(BASE_DIR, "output", "output.png"))
    return result


# ---------- UI ----------
with gr.Blocks(title="AI Image Background Remover") as demo:
    gr.Markdown(
        "# AI Image Background Remover\n"
        "1. Upload an image and press **Detect objects**.\n"
        "2. Tick objects (or click them in the preview).\n"
        "3. Choose keep/remove and press **Cut out**."
    )
    state = gr.State()

    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Upload Image")
            detect_btn = gr.Button("Detect objects", variant="primary")
        with gr.Column():
            preview = gr.Image(label="Detected objects (click to toggle)",
                               interactive=False)
            checks = gr.CheckboxGroup(label="Selected objects", choices=[])
            mode = gr.Radio(["Keep selected", "Remove selected"],
                            value="Keep selected", label="Mode")
            cut_btn = gr.Button("Cut out", variant="primary")

    out = gr.Image(type="pil", image_mode="RGBA", label="Result")

    detect_btn.click(detect, inp, [preview, checks, state])
    checks.change(redraw, [checks, state], preview)
    preview.select(toggle_on_click, [checks, state], checks)
    cut_btn.click(cut_out, [checks, mode, state], out)

if __name__ == "__main__":
    demo.launch()
