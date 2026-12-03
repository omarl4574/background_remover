# AI Image Background Remover

A simple web app that removes the background from photos. It uses **YOLO12** to find objects (people by default) and **Segment Anything (SAM)** to cut them out precisely, then returns a transparent PNG. You choose which detected objects to keep or remove. The interface is built with **Gradio**.

## How it works

1. **Upload** an image in the browser and press **Detect objects**.
2. **YOLO12** detects objects in the image (people by default, COCO class 0) and numbers each one on a preview.
3. **Choose** which objects to use by ticking them in the checklist or clicking them in the preview.
4. Pick a mode: **Keep selected** (remove everything else) or **Remove selected** (cut the chosen objects out).
5. Press **Cut out**. Each selected bounding box is passed to **SAM** as a prompt, and the masks are merged.
6. The result is returned as a full-resolution RGBA PNG.

## Features

- Drag-and-drop web interface
- Automatic detection with numbered boxes, so there is no manual outlining
- Select one, several, or all detected objects, by checkbox or by clicking the preview
- Keep or remove mode
- High-quality masks from SAM
- Transparent PNG output, with a copy saved to `output/output.png`
- Fast re-selection: SAM encodes the image once, so changing your selection is nearly instant
- Large images are downscaled for inference, and the mask is upscaled so the output stays full resolution
- Automatic GPU (CUDA) use with half precision, with CPU fallback

## Requirements

- Python 3.10 to 3.12 recommended (newer versions may lack PyTorch wheels)
- An NVIDIA GPU is strongly recommended. CPU works but is slow with the ViT-H model.

## Installation

```
git clone https://github.com/omarl4574/background_remover
cd background_remover

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install torch torchvision opencv-python numpy pillow gradio ultralytics
pip install git+https://github.com/facebookresearch/segment-anything.git
```

> For GPU support, install PyTorch using the command for your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/).

## Download the SAM checkpoint

The SAM weights are not included in this repo. Download one and place it in the project root:

| Model           | File                                                                                         | Size    | Notes                |
| --------------- | -------------------------------------------------------------------------------------------- | ------- | -------------------- |
| ViT-H (default) | [sam_vit_h_4b8939.pth](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth) | ~2.5 GB | Best quality         |
| ViT-B           | [sam_vit_b_01ec64.pth](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) | ~375 MB | Much faster, CPU-friendly |

If you use ViT-B, update these lines in `main.py`:

```python
MODEL_TYPE = "vit_b"
SAM_CHECKPOINT = os.path.join(BASE_DIR, "sam_vit_b_01ec64.pth")
```

The YOLO weights (`yolo12s.pt`) download automatically on first run.

## Usage

```
python main.py
```

Open the local URL printed in the terminal (usually `http://127.0.0.1:7860`), then:

1. Upload an image and press **Detect objects**.
2. Tick the objects you want (or click them in the preview).
3. Choose **Keep selected** or **Remove selected**.
4. Press **Cut out** and download the transparent result.

## Configuration

These settings are at the top of `main.py`:

| Setting          | Default        | What it does                                                                 |
| ---------------- | -------------- | ---------------------------------------------------------------------------- |
| `MODEL_TYPE`     | `"vit_h"`      | SAM variant (`vit_h`, `vit_l`, `vit_b`). Must match the checkpoint.          |
| `YOLO_WEIGHTS`   | `"yolo12s.pt"` | Detector size. `n`/`s`/`m` are faster, `l`/`x` are more accurate.            |
| `TARGET_CLASSES` | `{0}`          | COCO class IDs to detect. `{0}` is person, `None` detects every class.       |
| `MAX_SIDE`       | `1280`         | Longest image side used for inference. Lower is faster, higher is more detailed. |

## Project structure

```
.
├── main.py                  # App: detection, selection, segmentation, Gradio UI
├── sam_vit_h_4b8939.pth     # SAM checkpoint (download separately)
├── output/                  # Created on first run; holds output.png
└── README.md
```

## Limitations

- Only objects YOLO detects can be selected. Anything it misses cannot be picked.
- The SAM image embedding is held in one global predictor, which is fine for local use. Several simultaneous users would trigger re-encoding of each other's images.
- Click-to-select depends on your Gradio version supporting `.select()` on images. The checklist always works.
- Large models need significant VRAM (ViT-H is roughly 6 GB or more).

## Credits

- [Segment Anything](https://github.com/facebookresearch/segment-anything) by Meta AI
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [Gradio](https://www.gradio.app/)
