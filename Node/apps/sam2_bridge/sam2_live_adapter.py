#!/usr/bin/env python3
"""
Streaming SAM2 adapter for Ubiq Genie.

Protocol from Node:
  JSON header line with width, height, byteLength, requestId, peerId
  followed by one raw I420 frame payload.
  Or a JSON control line with type=input for remote clicks / confirm actions.

Protocol to Node:
  one JSON line per frame with requestId, peerId, source, trackId, polygons.
"""

import json
import os
import sys
import time
from typing import List, Tuple

import cv2
import numpy as np
import torch


SAM2_ROOT = "/home/ziwen/sam2-realtime"
CHECKPOINT = "/home/ziwen/sam2-realtime/checkpoints/sam2.1_hiera_small.pt"
MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"
WINDOW_NAME = "SAM2 Live RT_Video"

if SAM2_ROOT not in sys.path:
    sys.path.insert(0, SAM2_ROOT)

from sam2.build_sam import build_sam2_camera_predictor  # noqa: E402


def log(message: str) -> None:
    print(f"[sam2_live_adapter] {message}", file=sys.stderr, flush=True)


def read_exact(num_bytes: int) -> bytes:
    chunks = []
    remaining = num_bytes
    while remaining > 0:
        chunk = sys.stdin.buffer.read(remaining)
        if not chunk:
            raise EOFError("stdin closed while reading frame payload")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def i420_to_bgr(payload: bytes, width: int, height: int) -> np.ndarray:
    yuv = np.frombuffer(payload, dtype=np.uint8)
    expected = width * height * 3 // 2
    if yuv.size != expected:
        raise ValueError(f"bad I420 payload size {yuv.size}, expected {expected}")
    yuv = yuv.reshape((height * 3 // 2, width))
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)


def mask_logits_to_polygons(width: int, height: int, obj_ids, mask_logits) -> List[dict]:
    polygons = []
    if obj_ids is None or mask_logits is None:
        return polygons

    for idx, obj_id in enumerate(obj_ids):
        mask = (mask_logits[idx] > 0.0).squeeze().detach().cpu().numpy().astype(np.uint8)
        if mask.shape[:2] != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) < 20:
            continue

        epsilon = max(1.0, 0.01 * cv2.arcLength(contour, True))
        approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        points = [
            {
                "x": float(max(0, min(width - 1, x))) / max(1, width - 1),
                "y": float(max(0, min(height - 1, y))) / max(1, height - 1),
            }
            for x, y in approx
        ]
        if len(points) >= 3:
            polygons.append({
                "label": f"sam2_object_{int(obj_id)}",
                "confidence": 1.0,
                "points": points,
            })
    return polygons


def overlay_masks(frame_bgr: np.ndarray, obj_ids, mask_logits) -> np.ndarray:
    if obj_ids is None or mask_logits is None:
        return frame_bgr.copy()

    overlay = frame_bgr.copy()
    colors = [(0, 255, 0), (0, 180, 255), (255, 80, 80), (255, 0, 255)]
    height, width = frame_bgr.shape[:2]

    for idx, obj_id in enumerate(obj_ids):
        mask = (mask_logits[idx] > 0.0).squeeze().detach().cpu().numpy().astype(np.uint8)
        if mask.shape[:2] != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        color = colors[int(obj_id) % len(colors)]
        mask_bool = mask.astype(bool)
        for channel in range(3):
            overlay[:, :, channel] = np.where(
                mask_bool,
                (frame_bgr[:, :, channel] * 0.55 + color[channel] * 0.45).astype(np.uint8),
                overlay[:, :, channel],
            )
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color, 2)
    return overlay


def draw_hud(frame_bgr: np.ndarray, points: List[Tuple[int, int]], labels: List[int], tracking: bool) -> np.ndarray:
    out = frame_bgr.copy()
    height, width = out.shape[:2]
    cv2.rectangle(out, (0, 0), (width, 58), (25, 25, 25), -1)
    mode = "TRACKING" if tracking else "PROMPT"
    cv2.putText(out, f"SAM2 Live {mode}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
    cv2.putText(
        out,
        "L-click +  R-click -  SPACE start/reset prompt  c clear  q quit adapter",
        (8, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (220, 220, 220),
        1,
    )

    for idx, (point, label) in enumerate(zip(points, labels)):
        color = (0, 255, 0) if label == 1 else (0, 0, 255)
        cv2.circle(out, point, 7, color, -1)
        cv2.circle(out, point, 8, (255, 255, 255), 1)
        cv2.putText(out, str(idx), (point[0] + 9, point[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return out


def main() -> None:
    log("loading SAM2 camera predictor")
    torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    predictor = build_sam2_camera_predictor(MODEL_CONFIG, CHECKPOINT)
    log("ready: click the server window, then press SPACE to start tracking")

    points: List[Tuple[int, int]] = []
    labels: List[int] = []
    tracking = False
    initialized = False
    object_id = 1
    last_obj_ids = None
    last_mask_logits = None
    last_frame_rgb = None
    last_frame_size = None

    def mouse_callback(event, x, y, flags, param):
        nonlocal points, labels
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((int(x), int(y)))
            labels.append(1)
            log(f"positive click: {x},{y}")
        elif event == cv2.EVENT_RBUTTONDOWN:
            points.append((int(x), int(y)))
            labels.append(0)
            log(f"negative click: {x},{y}")

    def start_tracking_from_points() -> None:
        nonlocal tracking, initialized, last_obj_ids, last_mask_logits
        if points:
            tracking = True
            initialized = False
            last_obj_ids = None
            last_mask_logits = None
            log("tracking started/reset from current points")

    def clear_prompts() -> None:
        nonlocal tracking, initialized, last_obj_ids, last_mask_logits
        points.clear()
        labels.clear()
        tracking = False
        initialized = False
        last_obj_ids = None
        last_mask_logits = None
        log("cleared prompts")

    def handle_remote_input(message: dict) -> None:
        action = message.get("action") or message.get("type") or message.get("data")
        if action in ("input_point", "click"):
            if last_frame_size is None:
                log("remote click ignored: no frame size yet")
                return
            width, height = last_frame_size
            x_norm = float(message.get("x", 0.5))
            y_norm = float(message.get("y", 0.5))
            x = int(max(0, min(width - 1, round(x_norm * max(1, width - 1)))))
            y = int(max(0, min(height - 1, round(y_norm * max(1, height - 1)))))
            label = int(message.get("label", 1))
            points.append((x, y))
            labels.append(1 if label >= 0 else 0)
            log(f"remote {'positive' if label >= 0 else 'negative'} click: {x},{y}")
        elif action in ("confirm_points", "space") or message.get("key") == "space" or message.get("data") == "space":
            start_tracking_from_points()
        elif action == "clear" or message.get("key") == "c":
            clear_prompts()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, mouse_callback)

    while True:
        header_line = sys.stdin.buffer.readline()
        if not header_line:
            break

        try:
            header = json.loads(header_line.decode("utf-8"))
            if header.get("type") == "input":
                handle_remote_input(header)
                continue

            width = int(header["width"])
            height = int(header["height"])
            byte_length = int(header["byteLength"])
            payload = read_exact(byte_length)
            frame_bgr = i420_to_bgr(payload, width, height)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            last_frame_rgb = frame_rgb
            last_frame_size = (width, height)
        except Exception as exc:
            log(f"frame read error: {exc}")
            continue

        polygons = []
        frame_for_display = frame_bgr

        try:
            if tracking:
                with torch.inference_mode():
                    if not initialized:
                        predictor.load_first_frame(frame_rgb)
                        initialized = True

                    if last_mask_logits is None:
                        if not points:
                            tracking = False
                        else:
                            pts_np = np.array(points, dtype=np.float32)
                            lbl_np = np.array(labels, dtype=np.int32)
                            _, last_obj_ids, last_mask_logits = predictor.add_new_prompt(
                                frame_idx=0,
                                obj_id=object_id,
                                points=pts_np,
                                labels=lbl_np,
                                clear_old_points=True,
                            )
                    else:
                        last_obj_ids, last_mask_logits = predictor.track(frame_rgb)

                polygons = mask_logits_to_polygons(width, height, last_obj_ids, last_mask_logits)
                frame_for_display = overlay_masks(frame_bgr, last_obj_ids, last_mask_logits)
        except Exception as exc:
            log(f"SAM2 error: {exc}")

        display = draw_hud(frame_for_display, points, labels, tracking)
        cv2.imshow(WINDOW_NAME, display)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord(" "), 13):
            if points:
                start_tracking_from_points()
        elif key == ord("c"):
            clear_prompts()
        elif key in (ord("q"), 27):
            log("quit requested")
            break

        response = {
            "requestId": header.get("requestId"),
            "peerId": header.get("peerId"),
            "source": header.get("source", "sam2"),
            "trackId": header.get("trackId", "ar_video"),
            "timestampMs": header.get("timestampMs", int(time.time() * 1000)),
            "polygons": polygons,
            "tracking": tracking,
        }
        print(json.dumps(response, separators=(",", ":")), flush=True)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
