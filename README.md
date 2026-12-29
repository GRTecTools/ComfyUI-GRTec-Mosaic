# ComfyUI-GRTec-Mosaic

ComfyUI nodes for automatic mosaic on large images, using any
YOLO detection model you supply. It was built for genital mosaic,
but it is not limited to that: with a face or hand detection model
and the matching `target_classes`, the same nodes mosaic faces,
hands, or anything else a YOLO model can detect.

Detection runs on the whole image first, then on original-resolution
tiles only when nothing was found, so small subjects in high-res
output are still caught without slowing down every image.

Two nodes are included, with defaults tuned for genital mosaic
in each style:

- **Genital Mosaic Anime**
- **Genital Mosaic Photoreal**

## Installation

Install via ComfyUI Manager, or clone into `custom_nodes`:

```
cd ComfyUI/custom_nodes
git clone https://github.com/GRTecTools/ComfyUI-GRTec-Mosaic
```

## Detection models (not included)

Place YOLO models yourself in `ComfyUI/models/ultralytics/`.
Any YOLO detection model works: pick it in `model_name_1`
(and optionally a second one in `model_name_2`), then list the
class names you want mosaicked in `target_classes`.
For example, a face detection model with `target_classes: face`
mosaics faces, and a hand model does the same for hands.

The two genital-mosaic configurations below were verified on
fixed 24-image test sets:

### Download

- `640m.pt` (NudeNet, AGPL-3.0):
  https://github.com/notAI-tech/NudeNet/releases/download/v3.4-weights/640m.pt
- `model.pt` (deepghs anime_censor_detection, MIT):
  https://huggingface.co/deepghs/anime_censor_detection/resolve/main/censor_detect_v1.0_s/model.pt

Download both, and put them in `ComfyUI/models/ultralytics/`.

### Photoreal

- `640m.pt` (NudeNet, AGPL-3.0)
- `model_name_1`: `640m.pt`, `model_name_2`: `None`
- `target_classes`: `female_genitalia_exposed,male_genitalia_exposed`
- `confidence_1`: `0.40`, `mosaic_type`: `pixelate`,
  `mosaic_strength`: `manual`, `pixel_size`: `10`, `coverage`: `0`
- Result: 0 false positives, 1 insufficient, 1 leak / 24

### Anime

- `640m.pt` (NudeNet, AGPL-3.0) + `model.pt` (deepghs anime_censor_detection, MIT)
- `model_name_1`: `640m.pt`, `model_name_2`: `model.pt`
- `target_classes`: `female_genitalia_exposed,male_genitalia_exposed,pussy,penis`
- `confidence_1`: `0.25`, `mosaic_type`: `black_lines`,
  `mosaic_strength`: `manual`, `pixel_size`: `30`, `line_count`: `3`,
  `coverage`: `0`
- Result: no false positives, leaks on about 5/24.

Models are not bundled; download and use them under their licences.

## Inputs

1. `model_name_1` — first detection model
2. `model_name_2` — second model, or `None`
3. `target_classes` — comma-separated class names to mosaic
4. `confidence_1` — confidence threshold for model 1
5. `confidence_2` — for model 2; `0` means same as `confidence_1`
6. `mosaic_type` — `pixelate`, `gaussian_blur`, `median_blur`,
   `black_fill`, `white_fill`, `noise`, `dots`, `hexagon`,
   `black_lines`, `white_lines`, `censor_bar`
7. `mosaic_strength` — `manual` uses `pixel_size` directly;
   other values derive it from the image's long side
8. `pixel_size` — mosaic block size; line thickness for line types
9. `line_count` — number of lines for `black_lines` / `white_lines`
10. `mask_shape` — `rectangle`, `ellipse`, `circle`,
    `rounded_rectangle`
11. `coverage` — mask range. `0` is exactly the detected box,
    positive widens it, negative (down to `-1`) shrinks inside it
12. `mask_feather` — softens the mask edge
13. `detect_max_size` — detection resize size; larger is more
    accurate and slower
14. `use_tiles` — tile detection for small subjects
15. `tiles_only_if_needed` — tiles only when whole-image
    detection found nothing
16. `use_tiles_2` — tile detection for the second model
17. `device` — `cpu`, `cuda`, or `auto`. Use `cpu` alongside
    generation; `cuda` is fine for batch processing

Anus is only mosaicked if you include it in `target_classes`.

## License

AGPL-3.0-or-later (this node only; detection models keep their
own licences)

## Changelog

### 0.2.4 (2026-12-29)

- Node display names no longer carry the (GRTec) suffix

### 0.2.3 (2026-12-29)

- Re-release of 0.2.2 with no functional changes

### 0.2.2 (2026-12-28)

- Fixed node defaults: Anime now defaults to `640m.pt` + `model.pt`,
  Photoreal to `640m.pt` (previously no model default was set)
- `detect_max_size` can now be `0` for unlimited (original-size)
  detection

### 0.2.1 (2026-12-27)

- README generalised: any YOLO model works (faces, hands, etc.),
  not only genitals

### 0.2.0 (2026-12-27)

- Split into two nodes: Anime and Photoreal, each with tuned defaults
- `coverage` alone controls mask range (down to `-1.0` to shrink
  inside the detected box); removed `mask_expand` / `box_expand`
- Renamed inputs to `model_name_1` / `confidence_1`
- Removed the debug input from the node
- Line censoring: `black_lines`, `white_lines`, `censor_bar`
  with `line_count` and thickness via `pixel_size`

### 0.1.0 (2026-12-26)

- First upload: single Genital Mosaic node with whole-image and
  tile detection
