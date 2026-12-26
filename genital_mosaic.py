import os
import time

import torch
import torch.nn.functional as F

import folder_paths


_MODEL_CACHE = {}


def model_list():
    dirs = []
    try:
        dirs = list(folder_paths.get_folder_paths("ultralytics"))
    except Exception:
        pass
    base = os.path.join(folder_paths.models_dir, "ultralytics")
    if base not in dirs:
        dirs.append(base)

    out = []
    for directory in dirs:
        for root, _, files in os.walk(directory):
            for filename in files:
                if filename.lower().endswith(".pt"):
                    out.append(os.path.relpath(os.path.join(root, filename), directory))
    return sorted(set(out)) or ["sensitive_detect_v07.pt"]


def find_model(name):
    try:
        path = folder_paths.get_full_path("ultralytics", name)
        if path:
            return path
    except Exception:
        pass
    return os.path.join(folder_paths.models_dir, "ultralytics", name)


def load_model(name):
    path = find_model(name)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Genital Mosaic: detection model not found: {path}. "
            "Put a YOLO .pt model in ComfyUI/models/ultralytics/ and restart ComfyUI."
        )
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Genital Mosaic requires the Python package 'ultralytics'. "
            "Install it into the Python environment used by ComfyUI "
            "(see requirements.txt), then restart ComfyUI."
        ) from exc

    key = (path, os.path.getmtime(path))
    if key not in _MODEL_CACHE:
        # Keep up to 4 models cached. Clearing on every load made the
        # two-model setup reload both models on every run.
        while len(_MODEL_CACHE) >= 4:
            _MODEL_CACHE.pop(next(iter(_MODEL_CACHE)))
        _MODEL_CACHE[key] = YOLO(path)
    return _MODEL_CACHE[key]


MASK_SHAPES = ["rectangle", "ellipse", "circle", "rounded_rectangle"]

# Mosaic strength presets. The block size is derived from the image's long
# side, so the same setting looks the same at any resolution:
#   pixel_size = long_side / divisor
# "normal" follows the common Japanese guideline of long_side / 100.
# "manual" uses the pixel_size input as-is.
MOSAIC_STRENGTHS = {
    "manual": None,
    "very_light": 200,
    "light": 150,
    "normal": 100,
    "strong": 70,
    "very_strong": 50,
}


# Class-name aliases across detection models (e.g. NudeNet uses
# MALE_GENITALIA_EXPOSED where others use penis).
CLASS_ALIASES = {
    "penis": {"penis", "male_genitalia_exposed", "male_genitalia", "cock"},
    "pussy": {"pussy", "vagina", "female_genitalia_exposed", "female_genitalia"},
    "vagina": {"vagina", "pussy", "female_genitalia_exposed", "female_genitalia"},
    "anus": {"anus", "anus_exposed"},
    "nipple": {"nipple", "nipples", "nipple_f", "female_breast_exposed"},
}


def expand_targets(targets):
    expanded = set(targets)
    for name in targets:
        expanded |= CLASS_ALIASES.get(name, set())
    return expanded


def effective_pixel_size(strength, pixel_size, height, width):
    divisor = MOSAIC_STRENGTHS.get(strength)
    if not divisor:
        return pixel_size
    return max(4, min(256, round(max(height, width) / divisor)))
MOSAIC_TYPES = [
    "pixelate",
    "gaussian_blur",
    "median_blur",
    "black_fill",
    "white_fill",
    "noise",
    "dots",
    "hexagon",
]


def shape_mask(shape, box_w, box_h):
    """Boolean mask of `shape` inscribed in a box_w x box_h detection box."""
    if shape == "rectangle" or box_w <= 2 or box_h <= 2:
        return torch.ones((box_h, box_w), dtype=torch.bool)
    ys, xs = torch.meshgrid(
        torch.arange(box_h, dtype=torch.float32),
        torch.arange(box_w, dtype=torch.float32),
        indexing="ij",
    )
    cx, cy = (box_w - 1) / 2.0, (box_h - 1) / 2.0
    if shape == "ellipse":
        return ((xs - cx) / max(cx, 0.5)) ** 2 + ((ys - cy) / max(cy, 0.5)) ** 2 <= 1.0
    if shape == "circle":
        radius = min(cx, cy)
        return (xs - cx) ** 2 + (ys - cy) ** 2 <= radius**2
    if shape == "rounded_rectangle":
        radius = min(box_w, box_h) / 4.0
        dx = (xs - cx).abs() - (cx - radius)
        dy = (ys - cy).abs() - (cy - radius)
        outside = torch.clamp(dx, min=0) ** 2 + torch.clamp(dy, min=0) ** 2
        return (torch.maximum(dx, dy) <= 0) | (outside <= radius**2)
    return torch.ones((box_h, box_w), dtype=torch.bool)


def _gaussian_blur(x, sigma):
    """Separable gaussian blur on a BCHW tensor."""
    radius = max(1, int(sigma * 3 + 0.5))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32, device=x.device)
    kernel = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
    kernel = (kernel / kernel.sum()).to(x.dtype)
    channels = x.shape[1]
    padded = F.pad(x, (radius, radius, radius, radius), mode="reflect")
    weight_x = kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
    weight_y = kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
    blurred = F.conv2d(padded, weight_x, groups=channels)
    return F.conv2d(blurred, weight_y, groups=channels)


def _median_blur(x, kernel_size):
    """Median blur on a BCHW tensor, processed in row chunks to bound memory."""
    kernel_size = max(3, min(15, kernel_size | 1))
    pad = kernel_size // 2
    padded = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    batch, channels, height, width = x.shape
    out = torch.empty_like(x)
    chunk = 64
    for start in range(0, height, chunk):
        end = min(height, start + chunk)
        rows = padded[:, :, start:end + 2 * pad, :]
        patches = F.unfold(rows, kernel_size)  # B, C*k*k, L
        patches = patches.view(batch, channels, kernel_size * kernel_size, -1)
        out[:, :, start:end, :] = patches.median(dim=2).values.view(
            batch, channels, end - start, width
        )
    return out


def _pixelate(x, pixel_size):
    height, width = x.shape[2], x.shape[3]
    small = F.interpolate(
        x,
        size=(max(1, height // pixel_size), max(1, width // pixel_size)),
        mode="area",
    )
    return F.interpolate(small, size=(height, width), mode="nearest")


def _dots(x, pixel_size):
    """Pixelated colour shown as circles on black, one dot per block."""
    height, width = x.shape[2], x.shape[3]
    ys, xs = torch.meshgrid(
        torch.arange(height, dtype=torch.float32, device=x.device),
        torch.arange(width, dtype=torch.float32, device=x.device),
        indexing="ij",
    )
    dx = (xs % pixel_size) - pixel_size / 2.0 + 0.5
    dy = (ys % pixel_size) - pixel_size / 2.0 + 0.5
    inside = (dx**2 + dy**2 <= (pixel_size * 0.45) ** 2).to(x.dtype)
    return _pixelate(x, pixel_size) * inside[None, None]


def _hexagon(x, pixel_size):
    """Sample the image on a staggered lattice; cells come out hexagonal."""
    height, width = x.shape[2], x.shape[3]
    row_h = pixel_size * 0.8660254
    ys, xs = torch.meshgrid(
        torch.arange(height, dtype=torch.float32, device=x.device),
        torch.arange(width, dtype=torch.float32, device=x.device),
        indexing="ij",
    )
    row = torch.round(ys / row_h)
    offset = (row % 2) * (pixel_size / 2.0)
    col = torch.round((xs - offset) / pixel_size)
    center_x = col * pixel_size + offset
    center_y = row * row_h
    grid = torch.stack(
        [
            center_x / max(width - 1, 1) * 2 - 1,
            center_y / max(height - 1, 1) * 2 - 1,
        ],
        dim=-1,
    )[None].expand(x.shape[0], height, width, 2)
    return F.grid_sample(x, grid, mode="nearest", padding_mode="border", align_corners=True)


def apply_mosaic(image, masks, pixel_size, mosaic_type, mask_feather=0):
    """Apply `mosaic_type` inside `masks`. image: BHWC, masks: BHW."""
    x = image.permute(0, 3, 1, 2)
    if mosaic_type == "gaussian_blur":
        effect = _gaussian_blur(x, max(1.0, pixel_size / 2.0))
    elif mosaic_type == "median_blur":
        effect = _median_blur(x, pixel_size)
    elif mosaic_type == "black_fill":
        effect = torch.zeros_like(x)
    elif mosaic_type == "white_fill":
        effect = torch.ones_like(x)
    elif mosaic_type == "noise":
        generator = torch.Generator(device=image.device).manual_seed(0)
        effect = torch.rand(
            x.shape, generator=generator, device=image.device, dtype=x.dtype
        )
    elif mosaic_type == "dots":
        effect = _dots(x, pixel_size)
    elif mosaic_type == "hexagon":
        effect = _hexagon(x, pixel_size)
    else:  # pixelate
        effect = _pixelate(x, pixel_size)

    alpha = masks.to(device=image.device, dtype=image.dtype)[:, None]
    if mask_feather > 0:
        alpha = _gaussian_blur(alpha, max(0.5, mask_feather / 2.0)).clamp(0, 1)
    else:
        alpha = (alpha > 0.5).to(image.dtype)
    return (x * (1 - alpha) + effect * alpha).permute(0, 2, 3, 1)


class GenitalMosaic:
    """Detect regions with one or two YOLO models and mosaic them at full size.

    Detection runs on a downscaled copy, first on the whole image and then on
    overlapping tiles. This keeps small regions detectable in high-resolution
    images. The resulting mask (rectangle, ellipse, circle or rounded
    rectangle per detection box) is scaled back to the original image size
    before the mosaic is applied, so the rest of the image is not resized.
    The fill can be pixelate, gaussian/median blur, black/white fill, noise,
    dots or hexagon cells.
    """

    @classmethod
    def INPUT_TYPES(cls):
        models = model_list()
        return {
            "required": {
                "image": ("IMAGE",),
                "model_name": (models,),
                "confidence": ("FLOAT", {"default": 0.25, "min": 0.01, "max": 1.0, "step": 0.01}),
                "pixel_size": ("INT", {"default": 24, "min": 4, "max": 256}),
                "mask_expand": ("INT", {"default": 8, "min": 0, "max": 128}),
                "detect_max_size": ("INT", {"default": 1280, "min": 256, "max": 4096, "step": 64}),
                "target_classes": ("STRING", {"default": "pussy,penis,anus"}),
                "model_name_2": (["None"] + models,),
                "debug": ("BOOLEAN", {"default": False}),
                "mask_shape": (MASK_SHAPES, {"default": "rounded_rectangle"}),
                "mosaic_type": (MOSAIC_TYPES, {"default": "pixelate"}),
                "mask_feather": ("INT", {"default": 0, "min": 0, "max": 64}),
                "mosaic_strength": (list(MOSAIC_STRENGTHS), {"default": "normal"}),
                "device": (["cpu", "auto", "cuda"], {"default": "cpu"}),
                "box_expand": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05}),
                "use_tiles": ("BOOLEAN", {"default": True}),
                "confidence_2": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "tiles_only_if_needed": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "run"
    CATEGORY = "GRtec/image"

    def run(
        self,
        image,
        model_name,
        confidence,
        pixel_size,
        mask_expand,
        detect_max_size,
        target_classes,
        model_name_2="None",
        debug=False,
        mask_shape="rounded_rectangle",
        mosaic_type="pixelate",
        mask_feather=0,
        mosaic_strength="normal",
        device="cpu",
        box_expand=0.25,
        use_tiles=True,
        confidence_2=0.0,
        tiles_only_if_needed=True,
    ):
        import numpy as np

        model_specs = [(load_model(model_name), confidence)]
        if model_name_2 and model_name_2 not in ("None", model_name):
            model_specs.append(
                (load_model(model_name_2), confidence_2 or confidence)
            )

        targets = {
            target.strip().lower()
            for target in target_classes.split(",")
            if target.strip()
        }
        if not targets:
            targets = {"pussy", "penis", "anus"}
        elif "all" in targets:
            targets = set()  # empty set = no filtering below
        targets = expand_targets(targets)

        batch, height, width, _ = image.shape
        masks = torch.zeros((batch, height, width), dtype=torch.float32)

        # Aspect-preserving detection size (no independent 32px flooring,
        # which used to squeeze one axis by ~5%).
        scale = min(1.0, detect_max_size / max(height, width))
        detect_h = max(32, round(height * scale))
        detect_w = max(32, round(width * scale))
        small = F.interpolate(
            image.permute(0, 3, 1, 2),
            size=(detect_h, detect_w),
            mode="bilinear",
            align_corners=False,
        )

        # Crops in ORIGINAL image coordinates. Tiles are cut from the
        # original resolution so small regions really are enlarged for
        # the model; cutting them from the downscaled image only added
        # false positives. Each crop: (x1, y1, x2, y2, is_tile).
        crops = [(0, 0, width, height, False)]
        if use_tiles and max(height, width) > detect_max_size:
            for ty in range(3):
                for tx in range(2):
                    x1 = int(width * tx / 2)
                    y1 = int(height * ty / 3)
                    x2 = min(width, int(width * (tx + 1) / 2) + width // 4)
                    y2 = min(height, int(height * (ty + 1) / 3) + height // 6)
                    crops.append((x1, y1, x2, y2, True))

        use_cuda = device == "cuda" or (device == "auto" and torch.cuda.is_available())
        if debug:
            print("[GenitalMosaic] cuda:", use_cuda,
                  torch.cuda.get_device_name(0) if use_cuda else "-",
                  "image device:", image.device)

        progress = None
        try:
            from comfy.utils import ProgressBar
            progress = ProgressBar(batch * len(model_specs) * len(crops) + 2)
        except Exception:
            progress = None

        # Minimum pad in detection coordinates; box_expand adds a
        # proportional pad on top of this per detection.
        min_pad = mask_expand * scale

        for i in range(batch):
            candidates = []  # dicts in detection coordinates

            crop_arrays = []
            for cx1, cy1, cx2, cy2, is_tile in crops:
                if is_tile:
                    crop = image[i, cy1:cy2, cx1:cx2, :3]
                    array = (crop.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                else:
                    crop = small[i, :3]
                    array = (
                        crop.permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255
                    ).astype(np.uint8)
                crop_arrays.append(array[:, :, ::-1].copy())

            for model_index, (model, model_conf) in enumerate(model_specs):
                names = model.names or {}
                if debug:
                    print("[GenitalMosaic] model classes:", names)
                # A single-class model (e.g. seg models whose only class
                # is "item") means whatever the user picked the file for,
                # so it is always applied; target_classes cannot select
                # inside it.
                single_class = len(names) == 1
                class_ids = [
                    cid for cid, name in names.items()
                    if str(name).lower() in targets
                ] if targets and not single_class else None
                if targets and not single_class and not class_ids:
                    if debug:
                        print("[GenitalMosaic] model has no target class, skipped")
                    if progress is not None:
                        progress.update(len(crops))
                    continue

                # Collect candidates at a low threshold; the real
                # threshold and cross-checks are applied afterwards.
                collect_conf = model_conf
                whole_found = False
                for crop_index, ((cx1, cy1, cx2, cy2, is_tile), array) in enumerate(
                        zip(crops, crop_arrays)):
                    if is_tile and tiles_only_if_needed and whole_found:
                        if progress is not None:
                            progress.update(len(crops) - crop_index)
                        if debug:
                            print("[GenitalMosaic] tiles skipped: "
                                  "whole image already detected")
                        break
                    started = time.perf_counter()
                    results = model.predict(
                        [array],
                        conf=collect_conf,
                        imgsz=detect_max_size if not is_tile else min(detect_max_size, 1024),
                        half=False,
                        device=0 if use_cuda else "cpu",
                        classes=class_ids,
                        retina_masks=True,
                        verbose=False,
                    )
                    if progress is not None:
                        progress.update(1)
                    result = results[0]
                    detections = 0 if result.boxes is None else len(result.boxes)
                    if debug:
                        print("[GenitalMosaic] crop", (cx1, cy1, cx2, cy2),
                              "tile" if is_tile else "whole",
                              "detections:", detections,
                              f"{time.perf_counter() - started:.2f}s")
                    if not detections:
                        continue
                    if not is_tile:
                        whole_found = True
                    # Crop pixels -> detection coordinates.
                    crop_scale = (detect_w / width) if not is_tile else scale
                    for box_index, box in enumerate(result.boxes):
                        class_id = int(box.cls[0])
                        class_name = str(names.get(class_id, class_id))
                        if targets and not single_class \
                                and class_name.lower() not in targets:
                            continue
                        conf = float(box.conf[0])
                        x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
                        if debug:
                            print("[GenitalMosaic] box", class_name, conf,
                                  (int(x1), int(y1), int(x2), int(y2)),
                                  "tile" if is_tile else "whole")
                        # Touches an internal tile boundary (not the
                        # image edge): the object is cut off there,
                        # which is where foot/hand false positives came
                        # from. Such detections need support.
                        edge_touch = is_tile and (
                            (x1 <= 2 and cx1 > 0)
                            or (y1 <= 2 and cy1 > 0)
                            or (x2 >= (cx2 - cx1) - 2 and cx2 < width)
                            or (y2 >= (cy2 - cy1) - 2 and cy2 < height)
                        )
                        seg = None
                        masks_obj = getattr(result, "masks", None)
                        if masks_obj is not None \
                                and getattr(masks_obj, "data", None) is not None \
                                and box_index < len(masks_obj.data):
                            seg = masks_obj.data[box_index].float().cpu()
                        candidates.append({
                            "box": (
                                (cx1 + x1) * scale if is_tile else x1,
                                (cy1 + y1) * scale if is_tile else y1,
                                (cx1 + x2) * scale if is_tile else x2,
                                (cy1 + y2) * scale if is_tile else y2,
                            ),
                            "conf": conf,
                            "threshold": model_conf,
                            "model": model_index,
                            "class": class_name.lower(),
                            "tile": is_tile,
                            "edge": edge_touch,
                            "seg": seg,
                            "crop": (cx1, cy1, cx2, cy2),
                        })

            def iou(a, b):
                ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
                ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
                area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
                union = area_a + area_b - inter
                return inter / union if union > 0 else 0.0

            accepted = []
            for cand in candidates:
                if cand["conf"] < cand["threshold"]:
                    continue
                if cand["tile"] and cand["edge"]:
                    supported = any(
                        other is not cand
                        and other["conf"] >= other["threshold"]
                        and (not other["tile"] or other["model"] != cand["model"])
                        and iou(cand["box"], other["box"]) > 0.3
                        for other in candidates
                    )
                    if not supported:
                        if debug:
                            print("[GenitalMosaic] dropped unsupported "
                                  "tile-edge detection", cand["conf"])
                        continue
                accepted.append(cand)

            # NMS: keep the strongest of overlapping duplicates.
            accepted.sort(key=lambda c: -c["conf"])
            kept = []
            for cand in accepted:
                if any(other["model"] == cand["model"]
                       and other["class"] == cand["class"]
                       and iou(cand["box"], other["box"]) > 0.5
                       for other in kept):
                    continue
                kept.append(cand)
            if debug:
                print("[GenitalMosaic] candidates", len(candidates),
                      "accepted", len(accepted), "kept", len(kept))
                if not kept:
                    print("[GenitalMosaic] WARNING: no detection; "
                          "image passes through unmosaicked")

            mask = torch.zeros((detect_h, detect_w))
            for cand in kept:
                x1, y1, x2, y2 = cand["box"]
                pad_x = max(min_pad, (x2 - x1) * box_expand)
                pad_y = max(min_pad, (y2 - y1) * box_expand)
                bx1 = max(0, int(x1 - pad_x))
                by1 = max(0, int(y1 - pad_y))
                bx2 = min(detect_w, int(x2 + pad_x) + 1)
                by2 = min(detect_h, int(y2 + pad_y) + 1)
                if bx2 <= bx1 or by2 <= by1:
                    continue
                placed = False
                if cand["seg"] is not None:
                    seg = cand["seg"]
                    cx1, cy1, cx2, cy2 = cand["crop"]
                    # Seg mask is in crop pixels (retina_masks=True);
                    # resize the crop region to detection coordinates.
                    dx1, dy1 = int(cx1 * scale), int(cy1 * scale)
                    dx2, dy2 = int(cx2 * scale), int(cy2 * scale)
                    if not cand["tile"]:
                        dx1, dy1, dx2, dy2 = 0, 0, detect_w, detect_h
                    if seg.shape[-2:] != (dy2 - dy1, dx2 - dx1):
                        seg = F.interpolate(
                            seg[None, None], size=(dy2 - dy1, dx2 - dx1),
                            mode="nearest",
                        )[0, 0]
                    if float(seg.max()) > 0.5:
                        # Dilate the outline by the same pad as boxes.
                        pad = max(1, int(max(pad_x, pad_y)))
                        dilated = F.max_pool2d(
                            seg[None, None], (1, pad * 2 + 1),
                            stride=1, padding=(0, pad),
                        )
                        dilated = F.max_pool2d(
                            dilated, (pad * 2 + 1, 1),
                            stride=1, padding=(pad, 0),
                        )[0, 0]
                        region = mask[dy1:dy2, dx1:dx2]
                        mask[dy1:dy2, dx1:dx2] = torch.maximum(
                            region, dilated.to(region.dtype)
                        )
                        placed = True
                if not placed:
                    stamp = shape_mask(mask_shape, bx2 - bx1, by2 - by1)
                    region = mask[by1:by2, bx1:bx2]
                    mask[by1:by2, bx1:bx2] = torch.maximum(
                        region, stamp.to(region.dtype)
                    )

            masks[i] = F.interpolate(
                mask[None, None], size=(height, width), mode="nearest"
            )[0, 0]

        if progress is not None:
            progress.update(1)
        size = effective_pixel_size(mosaic_strength, pixel_size, height, width)
        if debug:
            print("[GenitalMosaic] strength", mosaic_strength, "pixel_size", size)
        started = time.perf_counter()
        output = apply_mosaic(image, masks, size, mosaic_type, mask_feather)
        if progress is not None:
            progress.update(1)
        if debug:
            print("[GenitalMosaic] apply_mosaic",
                  f"{time.perf_counter() - started:.2f}s")
        return (output, masks)

NODE_CLASS_MAPPINGS = {"GenitalMosaic": GenitalMosaic}
NODE_DISPLAY_NAME_MAPPINGS = {"GenitalMosaic": "Genital Mosaic (High-Res)"}
