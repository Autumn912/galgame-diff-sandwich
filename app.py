from __future__ import annotations

import base64
import io
import json
import re
import threading
import uuid
import webbrowser
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_file
from PIL import Image, UnidentifiedImageError


ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "configs"
CONFIG_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024


def _read_image(data: bytes, name: str) -> tuple[np.ndarray, bool]:
    try:
        with Image.open(io.BytesIO(data)) as image:
            has_alpha = "A" in image.getbands() or "transparency" in image.info
            rgba = image.convert("RGBA")
            return np.asarray(rgba).copy(), has_alpha
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"{name} 不是可读取的图片文件。") from exc


def _read_mask(data: bytes, width: int, height: int, name: str) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(data)) as image:
            rgba = image.convert("RGBA")
            luminance = np.asarray(rgba.convert("L"), dtype=np.float32)
            alpha = np.asarray(rgba.getchannel("A"), dtype=np.float32) / 255.0
            mask = Image.fromarray(np.rint(luminance * alpha).astype(np.uint8), mode="L")
            if mask.size != (width, height):
                mask = mask.resize((width, height), Image.Resampling.NEAREST)
            return np.asarray(mask).copy()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"{name} 遮罩无法读取。") from exc


def _params() -> dict[str, Any]:
    raw = request.form.get("params", "{}")
    try:
        values = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("合成参数格式无效。") from exc
    if not isinstance(values, dict):
        raise ValueError("合成参数格式无效。")

    def number(key: str, default: float, low: float, high: float) -> float:
        try:
            value = float(values.get(key, default))
        except (TypeError, ValueError):
            value = default
        return float(np.clip(value, low, high))

    return {
        "face_feather": number("face_feather", 15, 0, 100),
        "bangs_feather": number("bangs_feather", 2, 0, 50),
        "smart_hair": values.get("smart_hair", True) is not False,
        "hair_threshold": number("hair_threshold", 70, 0, 254),
        "hair_transition": number("hair_transition", 80, 1, 255),
        "hair_softness": number("hair_softness", 0, 0, 10),
        "auto_deghost": values.get("auto_deghost", False) is True,
        "bangs_opacity": number("bangs_opacity", 100, 0, 100) / 100.0,
        "color_strength": number("color_strength", 60, 0, 100) / 100.0,
        "dx": number("dx", 0, -200, 200),
        "dy": number("dy", 0, -200, 200),
        "scale": number("scale", 1, 0.5, 1.5),
    }


def _soft_mask(mask: np.ndarray, radius: float) -> np.ndarray:
    source = mask.astype(np.float32) / 255.0
    if radius <= 0:
        return source
    sigma = max(0.25, radius / 3.0)
    size = int(np.ceil(sigma * 6)) | 1
    return cv2.GaussianBlur(source, (size, size), sigmaX=sigma, sigmaY=sigma)


def _stable_region(base_alpha: np.ndarray, face: np.ndarray, bangs: np.ndarray) -> np.ndarray:
    h, w = base_alpha.shape
    expand = max(5, min(40, int(round(min(w, h) * 0.008))))
    kernel_size = expand * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    changing = cv2.dilate(np.maximum(face, bangs), kernel)
    stable = ((base_alpha > 20) & (changing < 40)).astype(np.uint8) * 255
    return stable


def _hair_mask(base: np.ndarray, brush: np.ndarray, values: dict[str, Any]) -> np.ndarray:
    """Derive protection from the brush without mutating either painted layer."""
    if not values["smart_hair"]:
        return _soft_mask(brush, values["bangs_feather"])
    rgb = base[:, :, :3].astype(np.float32)
    luminance = rgb[:, :, 0] * 0.299 + rgb[:, :, 1] * 0.587 + rgb[:, :, 2] * 0.114
    low = min(values["hair_threshold"], 254)
    high = min(255.0, low + values["hair_transition"])
    strands = np.clip((high - luminance) / (high - low), 0.0, 1.0)
    strands *= base[:, :, 3] > 0
    if values["hair_softness"] > 0:
        strands = _soft_mask(np.rint(strands * 255).astype(np.uint8), values["hair_softness"])
    # Feather only the painted boundary, leaving the luma matte sharp and linear.
    return _soft_mask(brush, values["bangs_feather"]) * strands


def _repair_middle(rgb: np.ndarray, alpha: np.ndarray, base: np.ndarray,
                   face: np.ndarray, hair: np.ndarray, manual: np.ndarray,
                   values: dict[str, Any]) -> np.ndarray:
    selected = manual > 0
    if values["auto_deghost"]:
        core = (hair >= 0.5).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        band = (cv2.dilate(core, kernel) > 0) & (hair < 0.05)
        source_gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        base_gray = cv2.cvtColor(base[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
        extra_dark = (source_gray < values["hair_threshold"]) & (base_gray - source_gray > 25)
        selected |= band & extra_dark & (face > 0)
    selected &= (alpha > 128) & (base[:, :, 3] > 0)
    mask = selected.astype(np.uint8) * 255
    if not np.any(mask):
        return rgb
    # Both masks live in the final master coordinates: alignment and manual
    # transform have already run; the top layer is restored after this step.
    return cv2.inpaint(rgb, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)


def _estimate_coarse(source_gray: np.ndarray, target_gray: np.ndarray,
                     stable: np.ndarray) -> tuple[np.ndarray, int]:
    height, width = target_gray.shape
    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    orb = cv2.ORB_create(nfeatures=6000, scaleFactor=1.2, nlevels=8,
                         edgeThreshold=15, fastThreshold=8)
    source_points, source_desc = orb.detectAndCompute(source_gray, stable)
    target_points, target_desc = orb.detectAndCompute(target_gray, stable)
    if source_desc is None or target_desc is None or len(source_points) < 8 or len(target_points) < 8:
        return identity, 0
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(source_desc, target_desc, k=2)
    good = [first for pair in pairs if len(pair) == 2
            for first, second in [pair] if first.distance < 0.76 * second.distance]
    if len(good) < 8:
        return identity, len(good)
    src = np.float32([source_points[item.queryIdx].pt for item in good])
    dst = np.float32([target_points[item.trainIdx].pt for item in good])
    affine, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0,
        maxIters=4000, confidence=0.995, refineIters=20
    )
    if affine is None or inliers is None or int(inliers.sum()) < 6:
        return identity, len(good)
    scale = float(np.hypot(affine[0, 0], affine[1, 0]))
    angle = float(np.degrees(np.arctan2(affine[1, 0], affine[0, 0])))
    if not (0.75 <= scale <= 1.33 and abs(angle) <= 20):
        return identity, len(good)
    # estimateAffinePartial2D constrains the transform to rotation, uniform
    # scale and translation; it cannot introduce shear.
    return affine.astype(np.float32), len(good)


def _align(base_rgb: np.ndarray, expression_rgb: np.ndarray, expression_alpha: np.ndarray,
           stable: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    h, w = base_rgb.shape[:2]
    base_gray = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2GRAY)
    source_gray = cv2.cvtColor(expression_rgb, cv2.COLOR_RGB2GRAY)
    coarse, matches = _estimate_coarse(source_gray, base_gray, stable)
    coarse_rgb = cv2.warpAffine(expression_rgb, coarse, (w, h), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    coarse_alpha = cv2.warpAffine(expression_alpha, coarse, (w, h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    coarse_gray = cv2.cvtColor(coarse_rgb, cv2.COLOR_RGB2GRAY)
    ecc = 0.0
    ecc_used = False
    warp = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    try:
        ecc, warp = cv2.findTransformECC(
            base_gray.astype(np.float32) / 255.0,
            coarse_gray.astype(np.float32) / 255.0,
            warp,
            cv2.MOTION_EUCLIDEAN,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6),
            inputMask=stable,
            gaussFiltSize=5,
        )
        ecc_used = True
        aligned_rgb = cv2.warpAffine(
            coarse_rgb, warp, (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
        )
        aligned_alpha = cv2.warpAffine(
            coarse_alpha, warp, (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
    except cv2.error:
        aligned_rgb, aligned_alpha = coarse_rgb, coarse_alpha
    return aligned_rgb, aligned_alpha, {
        "feature_matches": matches,
        "ecc_score": round(float(ecc), 4) if ecc_used else None,
        "ecc_used": ecc_used,
    }


def _remove_flat_border(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Create a conservative matte for common white/solid AI-image backdrops."""
    h, w = rgb.shape[:2]
    patch = max(2, min(h, w) // 35)
    corners = np.concatenate((
        rgb[:patch, :patch].reshape(-1, 3),
        rgb[:patch, -patch:].reshape(-1, 3),
        rgb[-patch:, :patch].reshape(-1, 3),
        rgb[-patch:, -patch:].reshape(-1, 3),
    ), axis=0)
    corner_medians = np.array([
        np.median(rgb[:patch, :patch].reshape(-1, 3), axis=0),
        np.median(rgb[:patch, -patch:].reshape(-1, 3), axis=0),
        np.median(rgb[-patch:, :patch].reshape(-1, 3), axis=0),
        np.median(rgb[-patch:, -patch:].reshape(-1, 3), axis=0),
    ])
    background = np.median(corners, axis=0)
    if float(np.max(np.linalg.norm(corner_medians - background, axis=1))) > 34:
        return alpha

    distance = np.linalg.norm(rgb.astype(np.float32) - background.reshape(1, 1, 3), axis=2)
    connected_candidate = (distance < 62).astype(np.uint8)
    count, labels = cv2.connectedComponents(connected_candidate, connectivity=8)
    edge_labels = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    is_backdrop = np.isin(labels, edge_labels[edge_labels != 0])
    if count <= 1 or not np.any(is_backdrop):
        return alpha
    matte = np.ones((h, w), dtype=np.float32)
    matte[is_backdrop] = np.clip((distance[is_backdrop] - 10.0) / 48.0, 0.0, 1.0)
    return np.rint(alpha.astype(np.float32) * matte).astype(np.uint8)


def _match_color(base_rgb: np.ndarray, source_rgb: np.ndarray, source_alpha: np.ndarray,
                 face_mask: np.ndarray, bangs_mask: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0:
        return source_rgb
    h, w = face_mask.shape
    k = max(3, min(61, int(round(min(w, h) * 0.03)) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dilated = cv2.dilate(face_mask, kernel) > 12
    eroded = cv2.erode(face_mask, kernel) > 12
    ring = dilated & ~eroded
    if not np.any(ring):
        ring = face_mask > 32
    if np.any(bangs_mask):
        bangs_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        ring &= cv2.dilate(bangs_mask, bangs_kernel) < 32
    valid = ring & (source_alpha > 150)
    if int(valid.sum()) < 24:
        valid = (face_mask > 128) & (bangs_mask < 32) & (source_alpha > 150)
    if int(valid.sum()) < 24:
        return source_rgb

    base_lab = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    source_lab = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    # Median deltas make the correction less sensitive to brows, eyes and mouth.
    delta = np.median(base_lab[valid] - source_lab[valid], axis=0)
    delta = np.clip(delta, np.array([-24.0, -16.0, -16.0]), np.array([24.0, 16.0, 16.0]))
    corrected = np.clip(source_lab + delta.reshape(1, 1, 3) * strength, 0, 255).astype(np.uint8)
    return cv2.cvtColor(corrected, cv2.COLOR_LAB2RGB)


def _compose(base_bytes: bytes, expression_bytes: bytes, face_bytes: bytes,
             bangs_mask_bytes: bytes, external_bangs_bytes: bytes | None,
             values: dict[str, Any], repair_bytes: bytes | None = None) -> tuple[bytes, dict[str, Any]]:
    base, _ = _read_image(base_bytes, "母版")
    expression, _ = _read_image(expression_bytes, "表情图")
    base_h, base_w = base.shape[:2]
    face_mask = _read_mask(face_bytes, base_w, base_h, "表情区")
    bangs_mask = _read_mask(bangs_mask_bytes, base_w, base_h, "刘海区")

    if expression.shape[1] != base_w or expression.shape[0] != base_h:
        expression_image = Image.fromarray(expression, mode="RGBA")
        expression = np.asarray(expression_image.resize(
            (base_w, base_h), Image.Resampling.LANCZOS
        )).copy()
    base_rgb = base[:, :, :3]
    base_alpha = base[:, :, 3].copy()
    expr_rgb = expression[:, :, :3]
    expr_alpha = expression[:, :, 3].copy()
    if not np.any(expr_alpha < 250):
        expr_alpha = _remove_flat_border(expr_rgb, expr_alpha)

    stable = _stable_region(base_alpha, face_mask, bangs_mask)
    aligned_rgb, aligned_alpha, alignment = _align(base_rgb, expr_rgb, expr_alpha, stable)

    scale = values["scale"]
    dx, dy = values["dx"], values["dy"]
    center_x, center_y = (base_w - 1) / 2.0, (base_h - 1) / 2.0
    manual = np.array([
        [scale, 0.0, center_x * (1.0 - scale) + dx],
        [0.0, scale, center_y * (1.0 - scale) + dy],
    ], dtype=np.float32)
    if abs(scale - 1) > 1e-7 or abs(dx) > 1e-7 or abs(dy) > 1e-7:
        aligned_rgb = cv2.warpAffine(aligned_rgb, manual, (base_w, base_h),
                                     flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=(0, 0, 0))
        aligned_alpha = cv2.warpAffine(aligned_alpha, manual, (base_w, base_h),
                                       flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                       borderValue=0)

    top_mask = _hair_mask(base, bangs_mask, values)
    repair_mask = _read_mask(repair_bytes, base_w, base_h, "重影修复") if repair_bytes else np.zeros_like(face_mask)
    aligned_rgb = _repair_middle(
        aligned_rgb, aligned_alpha, base, face_mask, top_mask, repair_mask, values
    )
    real_bangs = np.rint(top_mask * 255).astype(np.uint8)
    adjusted_rgb = _match_color(
        base_rgb, aligned_rgb, aligned_alpha, face_mask, real_bangs, values["color_strength"]
    )

    bangs_priority = top_mask
    face_source = np.rint(
        face_mask.astype(np.float32) * (1.0 - bangs_priority)
    ).astype(np.uint8)
    face = _soft_mask(face_source, values["face_feather"])
    # Keep the blue protection region excluded even after feathering the face edge.
    face *= 1.0 - bangs_priority
    face *= base_alpha.astype(np.float32) / 255.0
    face *= aligned_alpha.astype(np.float32) / 255.0
    result_rgb = base_rgb.astype(np.float32) * (1.0 - face[:, :, None]) + \
        adjusted_rgb.astype(np.float32) * face[:, :, None]

    if external_bangs_bytes:
        external, _ = _read_image(external_bangs_bytes, "外部刘海")
        if external.shape[1] != base_w or external.shape[0] != base_h:
            external_image = Image.fromarray(external, mode="RGBA")
            external = np.asarray(external_image.resize(
                (base_w, base_h), Image.Resampling.LANCZOS
            )).copy()
        top_rgb = external[:, :, :3]
        top_alpha = external[:, :, 3].astype(np.float32) / 255.0
    else:
        top_rgb = base_rgb
        top_alpha = base_alpha.astype(np.float32) / 255.0
    top_weight = top_mask * top_alpha * values["bangs_opacity"]
    result_rgb = top_rgb.astype(np.float32) * top_weight[:, :, None] + \
        result_rgb * (1.0 - top_weight[:, :, None])

    result = np.empty_like(base)
    result[:, :, :3] = np.clip(np.rint(result_rgb), 0, 255).astype(np.uint8)
    result[:, :, 3] = base_alpha
    buffer = io.BytesIO()
    Image.fromarray(result, mode="RGBA").save(buffer, format="PNG", optimize=True)
    alignment["dimensions"] = [base_w, base_h]
    return buffer.getvalue(), alignment


def _error(message: str, status: int = 400):
    return jsonify({"error": message}), status


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/api/configs")
def list_configs():
    items = []
    for path in sorted(CONFIG_DIR.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True):
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
            items.append({"id": path.stem, "name": config.get("name", path.stem),
                          "width": config.get("width"), "height": config.get("height")})
        except (OSError, json.JSONDecodeError):
            continue
    return jsonify(items)


@app.post("/api/configs")
def save_config():
    required = ["face_mask", "bangs_mask"]
    if any(request.files.get(key) is None for key in required):
        return _error("保存配置需要表情区和刘海区遮罩。")
    name = (request.form.get("name") or "").strip()
    if not name:
        return _error("请填写角色配置名称。")
    config_id = request.form.get("id", "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", config_id):
        config_id = uuid.uuid4().hex
    try:
        width = max(1, min(30000, int(request.form.get("width", "1"))))
        height = max(1, min(30000, int(request.form.get("height", "1"))))
        params = json.loads(request.form.get("params", "{}"))
        if not isinstance(params, dict):
            raise ValueError
    except (TypeError, ValueError, json.JSONDecodeError):
        return _error("尺寸或参数无效。")

    face_data = request.files["face_mask"].read()
    bangs_data = request.files["bangs_mask"].read()
    # Decode before saving so malformed uploads never become a broken config.
    try:
        face = _read_mask(face_data, width, height, "表情区")
        bangs = _read_mask(bangs_data, width, height, "刘海区")
    except ValueError as exc:
        return _error(str(exc))
    Image.fromarray(face, mode="L").save(CONFIG_DIR / f"{config_id}.face.png", format="PNG")
    Image.fromarray(bangs, mode="L").save(CONFIG_DIR / f"{config_id}.bangs.png", format="PNG")

    external_file = request.files.get("external_bangs")
    has_external = bool(external_file and external_file.filename)
    if has_external:
        external_data = external_file.read()
        try:
            _read_image(external_data, "外部刘海")
        except ValueError as exc:
            return _error(str(exc))
        (CONFIG_DIR / f"{config_id}.external.png").write_bytes(external_data)
    else:
        (CONFIG_DIR / f"{config_id}.external.png").unlink(missing_ok=True)
    metadata = {"name": name, "width": width, "height": height,
                "params": params, "has_external_bangs": has_external}
    (CONFIG_DIR / f"{config_id}.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return jsonify({"id": config_id, "name": name})


@app.get("/api/configs/<config_id>")
def load_config(config_id: str):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", config_id):
        return _error("配置编号无效。")
    metadata_path = CONFIG_DIR / f"{config_id}.json"
    if not metadata_path.is_file():
        return _error("找不到这个配置。", 404)
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        face_data = (CONFIG_DIR / f"{config_id}.face.png").read_bytes()
        bangs_data = (CONFIG_DIR / f"{config_id}.bangs.png").read_bytes()
    except (OSError, json.JSONDecodeError):
        return _error("配置文件不完整或无法读取。", 500)
    result = dict(metadata)
    result["id"] = config_id
    result["face_mask"] = "data:image/png;base64," + base64.b64encode(face_data).decode("ascii")
    result["bangs_mask"] = "data:image/png;base64," + base64.b64encode(bangs_data).decode("ascii")
    external_path = CONFIG_DIR / f"{config_id}.external.png"
    if external_path.is_file():
        result["external_bangs"] = "data:image/png;base64," + \
            base64.b64encode(external_path.read_bytes()).decode("ascii")
    return jsonify(result)


@app.post("/api/compose")
def compose():
    for key in ("base", "expression", "face_mask", "bangs_mask"):
        if request.files.get(key) is None:
            return _error(f"缺少必需文件：{key}")
    try:
        result, alignment = _compose(
            request.files["base"].read(),
            request.files["expression"].read(),
            request.files["face_mask"].read(),
            request.files["bangs_mask"].read(),
            request.files["external_bangs"].read() if request.files.get("external_bangs") else None,
            _params(),
            request.files["repair_mask"].read() if request.files.get("repair_mask") else None,
        )
    except ValueError as exc:
        return _error(str(exc))
    except cv2.error as exc:
        return _error(f"OpenCV 合成失败：{exc}", 500)
    response = send_file(io.BytesIO(result), mimetype="image/png", download_name="preview.png")
    response.headers["X-Alignment"] = json.dumps(alignment, ensure_ascii=False)
    return response


@app.post("/api/batch")
def batch():
    expressions = request.files.getlist("expressions")
    if not expressions:
        return _error("请先导入至少一张表情图。")
    for key in ("base", "face_mask", "bangs_mask"):
        if request.files.get(key) is None:
            return _error(f"缺少必需文件：{key}")
    base_data = request.files["base"].read()
    face_data = request.files["face_mask"].read()
    bangs_data = request.files["bangs_mask"].read()
    external_data = request.files["external_bangs"].read() if request.files.get("external_bangs") else None
    values = _params()
    prefix = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", request.form.get("prefix", "diff")).strip(" .")
    prefix = prefix or "diff"
    buffer = io.BytesIO()
    try:
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
            for index, uploaded in enumerate(expressions, start=1):
                name = uploaded.filename or f"expression_{index}.png"
                stem = Path(name.replace("\\", "/")).name.rsplit(".", 1)[0]
                stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem).strip(" .") or f"expression_{index}"
                image, _ = _compose(
                    base_data, uploaded.read(), face_data, bangs_data, external_data, values,
                    request.files[f"repair_{index - 1}"].read()
                    if request.files.get(f"repair_{index - 1}") else None,
                )
                archive.writestr(f"{prefix}_{stem}.png", image)
    except (ValueError, cv2.error) as exc:
        return _error(f"批量合成失败：{exc}", 400)
    buffer.seek(0)
    return send_file(buffer, mimetype="application/zip", as_attachment=True,
                     download_name=f"{prefix}_expressions.zip")


@app.errorhandler(413)
def too_large(_error):
    return _error("上传文件总量超过 512 MB。", 413)


def main():
    host, port = "127.0.0.1", 8765
    url = f"http://{host}:{port}"
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    print(f"Galgame 差分立绘三明治合成工具：{url}")
    app.run(host=host, port=port, debug=False, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
