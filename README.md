# ComfyUI-GRTec-Mosaic

ComfyUI node for automatic genital mosaic on large images.

GRTec — Grit & Refinement Technique.

## Installation

Install via ComfyUI Manager, or clone into `custom_nodes`:

```
cd ComfyUI/custom_nodes
git clone https://github.com/GRTecTools/ComfyUI-GRTec-Mosaic
```

## Detection models (not included)

This node uses YOLO detection models that you place yourself in
`ComfyUI/models/ultralytics/`. Recommended:

- `pussyV2.pt` and `penisV2.pt` — download from Civitai
  (model #132388) and place them in the folder above.

Segmentation models are also supported.

## Usage

Add the **Genital Mosaic (High-Res)** node after image generation.
Select your detection model(s), set confidence around 0.50, and
choose target classes (e.g. `pussy,penis`).

## License

MIT
