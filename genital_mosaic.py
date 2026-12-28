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
    "black_lines",
    "white_lines",
    "censor_bar",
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


def apply_mosaic(image, masks, pixel_size, mosaic_type, mask_feather=0, boxes=None, line_count=3):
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
    elif mosaic_type in ("black_lines", "censor_bar"):
        effect = torch.zeros_like(x)
    elif mosaic_type == "white_lines":
        effect = torch.ones_like(x)
    elif mosaic_type == "hexagon":
        effect = _hexagon(x, pixel_size)
    else:  # pixelate
        effect = _pixelate(x, pixel_size)

    alpha = masks.to(device=image.device, dtype=image.dtype)[:, None]
    if mosaic_type in ("black_lines", "white_lines", "censor_bar") and boxes:
        # Exactly line_count bars spread across each detected region.
        height, width = image.shape[1], image.shape[2]
        bars = torch.zeros_like(alpha)
        count = 1 if mosaic_type == "censor_bar" else max(1, line_count)
        for i, regions in enumerate(boxes):
            for bx1, by1, bx2, by2 in regions:
                x1, x2 = max(0, int(bx1)), min(width, int(bx2) + 1)
                y1, y2 = max(0, int(by1)), min(height, int(by2) + 1)
                if x2 <= x1 or y2 <= y1:
                    continue
                region_h = y2 - y1
                thickness = max(2, pixel_size)
                for n in range(count):
                    cy = y1 + int(region_h * (n + 0.5) / count)
                    top = max(y1, cy - thickness // 2)
                    bottom = min(y2, top + thickness)
                    bars[i, 0, top:bottom, x1:x2] = 1.0
        alpha = alpha * bars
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
                # --- detection ---
                "image": ("IMAGE",),
                "model_name_1": (models, {"default": "640m.pt" if "640m.pt" in models else (models[0] if models else "None")}),
                "model_name_2": (["None"] + models, {"default": "model.pt" if "model.pt" in models else "None"}),
                "target_classes": ("STRING", {"default": "female_genitalia_exposed,male_genitalia_exposed,pussy,penis"}),
                "confidence_1": ("FLOAT", {"default": 0.25, "min": 0.01, "max": 1.0, "step": 0.01}),
                "confidence_2": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                # --- mosaic look ---
                "mosaic_type": (MOSAIC_TYPES, {"default": "black_lines"}),
                "mosaic_strength": (list(MOSAIC_STRENGTHS), {"default": "manual"}),
                "pixel_size": ("INT", {"default": 30, "min": 4, "max": 256}),
                "line_count": ("INT", {"default": 3, "min": 1, "max": 20}),
                "mask_shape": (MASK_SHAPES, {"default": "rounded_rectangle"}),
                # coverage < 1 tightens the region (anime: ~0.3),
                # > 1 widens it. Scales both box pad and seg dilation;
                # below 1 the seg mask itself is eroded.
                "coverage": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 2.0, "step": 0.05}),
                "mask_feather": ("INT", {"default": 0, "min": 0, "max": 64}),
                # --- detection detail / speed ---
                "detect_max_size": ("INT", {"default": 1280, "min": 0, "max": 4096, "step": 64}),  # 0 = unlimited (original size)
                "use_tiles": ("BOOLEAN", {"default": True}),
                "tiles_only_if_needed": ("BOOLEAN", {"default": True}),
                "use_tiles_2": ("BOOLEAN", {"default": False}),
                "device": (["cpu", "auto", "cuda"], {"default": "cpu"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "run"
    CATEGORY = "GRTec/image"

    def run(
        self,
        image,
        model_name_1,
        model_name_2="None",
        target_classes="pussy,penis,anus",
        confidence_1=0.25,
        confidence_2=0.0,
        mosaic_type="pixelate",
        mosaic_strength="normal",
        pixel_size=24,
        line_count=3,
        mask_shape="rounded_rectangle",
        coverage=1.0,
        mask_feather=0,
        detect_max_size=1280,
        use_tiles=True,
        tiles_only_if_needed=True,
        use_tiles_2=True,
        device="cpu",
    ):

        import numpy as np

        model_specs = [(load_model(model_name_1), confidence_1)]
        if model_name_2 and model_name_2 not in ("None", model_name_1):
            model_specs.append(
                (load_model(model_name_2), confidence_2 or confidence_1)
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
        kept_boxes = [[] for _ in range(batch)]

        # Aspect-preserving detection size (no independent 32px flooring,
        # which used to squeeze one axis by ~5%).
        scale = 1.0 if detect_max_size == 0 else min(1.0, detect_max_size / max(height, width))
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
        if use_tiles and detect_max_size > 0 and max(height, width) > detect_max_size:
            for ty in range(3):
                for tx in range(2):
                    x1 = int(width * tx / 2)
                    y1 = int(height * ty / 3)
                    x2 = min(width, int(width * (tx + 1) / 2) + width // 4)
                    y2 = min(height, int(height * (ty + 1) / 3) + height // 6)
                    crops.append((x1, y1, x2, y2, True))

        use_cuda = device == "cuda" or (device == "auto" and torch.cuda.is_available())
        progress = None
        try:
            from comfy.utils import ProgressBar
            progress = ProgressBar(batch * len(model_specs) * len(crops) + 2)
        except Exception:
            progress = None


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
                    if progress is not None:
                        progress.update(len(crops))
                    continue

                # Collect candidates at a low threshold; the real
                # threshold and cross-checks are applied afterwards.
                collect_conf = model_conf
                whole_found = False
                for crop_index, ((cx1, cy1, cx2, cy2, is_tile), array) in enumerate(
                        zip(crops, crop_arrays)):
                    if is_tile and model_index == 1 and not use_tiles_2:
                        if progress is not None:
                            progress.update(len(crops) - crop_index)
                        break
                    if is_tile and tiles_only_if_needed and whole_found:
                        if progress is not None:
                            progress.update(len(crops) - crop_index)
                        break
                    started = time.perf_counter()
                    results = model.predict(
                        [array],
                        conf=collect_conf,
                        imgsz=(max(height, width) if detect_max_size == 0 else detect_max_size) if not is_tile else (1024 if detect_max_size == 0 else min(detect_max_size, 1024)),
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
                        continue
                accepted.append(cand)

            # NMS: keep the strongest of overlapping duplicates.
            accepted.sort(key=lambda c: -c["conf"])
            kept = []
            for cand in accepted:
                duplicate = next(
                    (other for other in kept
                     if not (cand["box"][2] < other["box"][0] or other["box"][2] < cand["box"][0]
                         or cand["box"][3] < other["box"][1] or other["box"][3] < cand["box"][1])), None)
                if duplicate is not None:
                    # Same region found by another model/class: merge
                    # into one box so line censoring draws once.
                    a, b = duplicate["box"], cand["box"]
                    duplicate["box"] = (min(a[0], b[0]), min(a[1], b[1]),
                                        max(a[2], b[2]), max(a[3], b[3]))
                    continue
                kept.append(cand)
            mask = torch.zeros((detect_h, detect_w))
            for cand in kept:
                x1, y1, x2, y2 = cand["box"]
                pad_x = (x2 - x1) * 0.25 * coverage
                pad_y = (y2 - y1) * 0.25 * coverage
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
                        if coverage < 1.0:
                            # Tighten: erode the seg outline itself.
                            # Cap erosion at a quarter of the seg's
                            # smaller side so small/distant detections
                            # shrink instead of vanishing entirely.
                            ys, xs = torch.nonzero(seg > 0.5, as_tuple=True)
                            seg_w = int(xs.max() - xs.min() + 1)
                            seg_h = int(ys.max() - ys.min() + 1)
                            erode = int((1.0 - coverage) * 12 * scale * 4)
                            erode = min(erode, int(min(seg_w, seg_h) * 0.25))
                            if erode > 0:
                                seg = 1.0 - F.max_pool2d(
                                    (1.0 - seg)[None, None],
                                    (erode * 2 + 1, erode * 2 + 1),
                                    stride=1, padding=erode,
                                )[0, 0]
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
                        if float(dilated.max()) > 0.5:
                            region = mask[dy1:dy2, dx1:dx2]
                            mask[dy1:dy2, dx1:dx2] = torch.maximum(
                                region, dilated.to(region.dtype)
                            )
                            placed = True
                        # else: erosion wiped the seg out; fall through
                        # to the box stamp below instead of leaking.
                if not placed:
                    stamp = shape_mask(mask_shape, bx2 - bx1, by2 - by1)
                    region = mask[by1:by2, bx1:bx2]
                    mask[by1:by2, bx1:bx2] = torch.maximum(
                        region, stamp.to(region.dtype)
                    )

            for cand in kept:
                bx1, by1, bx2, by2 = cand["box"]
                kept_boxes[i].append((bx1 / scale, by1 / scale,
                                      bx2 / scale, by2 / scale))
            masks[i] = F.interpolate(
                mask[None, None], size=(height, width), mode="nearest"
            )[0, 0]

        if progress is not None:
            progress.update(1)
        size = effective_pixel_size(mosaic_strength, pixel_size, height, width)
        started = time.perf_counter()
        output = apply_mosaic(image, masks, size, mosaic_type, mask_feather, kept_boxes, line_count)
        if progress is not None:
            progress.update(1)
        return (output, masks)


class GenitalMosaicAnime(GenitalMosaic):
    pass


class GenitalMosaicPhotoreal(GenitalMosaic):
    @classmethod
    def INPUT_TYPES(cls):
        types = super().INPUT_TYPES()
        req = types["required"]
        models = model_list()
        req["model_name_1"] = (models, {"default": "640m.pt" if "640m.pt" in models else (models[0] if models else "None")})
        req["model_name_2"] = (["None"] + models,
                               {"default": "None"})
        req["target_classes"] = (
            "STRING",
            {"default": "female_genitalia_exposed,male_genitalia_exposed"},
        )
        req["confidence_1"] = ("FLOAT", {"default": 0.40, "min": 0.01,
                                       "max": 1.0, "step": 0.01})
        req["mosaic_type"] = (MOSAIC_TYPES, {"default": "pixelate"})
        req["mosaic_strength"] = (list(MOSAIC_STRENGTHS),
                                  {"default": "manual"})
        req["pixel_size"] = ("INT", {"default": 10, "min": 4, "max": 256})
        req["coverage"] = ("FLOAT", {"default": 0.0, "min": -1.0,
                                     "max": 2.0, "step": 0.05})
        return types


NODE_CLASS_MAPPINGS = {
    "GenitalMosaicAnime": GenitalMosaicAnime,
    "GenitalMosaicPhotoreal": GenitalMosaicPhotoreal,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "GenitalMosaicAnime": "Genital Mosaic Anime (GRTec)",
    "GenitalMosaicPhotoreal": "Genital Mosaic Photoreal (GRTec)",
}
