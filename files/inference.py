"""Detect usable tools/supports for one of the 14 reference task IDs.
Saves annotated JPG and JSON boxes with FiLM modulation diagnostics.
"""

import argparse
import json
import time
import torch
import cv2
from pathlib import Path

from models.task_model import build_task_model, validate_checkpoint
from utils.postprocess import task_nms

from configs.task_config import TASK_NAMES, PATHS, MODEL_CONFIG, FILM_CONFIG
from models.film_injection import FiLMHookManager

# ── Colors per task ────────────────────────────────────────────────────────────
PALETTE = [
    (255,  56,  56), (255, 157, 151), (255, 112,  31), (255, 178,  29),
    (207, 210,  49), ( 72, 249,  10), (146, 204,  23), ( 61, 219, 134),
    ( 26, 147,  52), (  0, 212, 187), ( 44, 153, 168), (  0, 194, 255),
    ( 52,  69, 147), (100, 115, 255),
]
NO_OBJECT_COLOR = (128, 128, 128)


def draw_boxes(image, detections, task_id, task_name, conf_thresh=0.25):
    color = PALETTE[task_id % len(PALETTE)] if task_id >= 0 else NO_OBJECT_COLOR
    for det in detections:
        x1, y1, x2, y2, conf, cls = det[:6]
        if conf < conf_thresh:
            continue
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        label = f"[T{task_id}] {task_name[:20]} {conf:.2f}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(image, (x1, y1 - h - 4), (x1 + w, y1), color, -1)
        cv2.putText(image, label, (x1, y1 - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return image


def draw_no_object_banner(image, task_id, task_name):
    h, w = image.shape[:2]
    banner_text = f"Task {task_id}: {task_name} — NO OBJECT FOUND"
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (w, 40), (40, 40, 40), -1)
    cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
    cv2.putText(image, banner_text, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, NO_OBJECT_COLOR, 2)
    return image


def load_model(checkpoint_path: str, device: torch.device):
    ck = torch.load(checkpoint_path, map_location=device, weights_only=False)
    validate_checkpoint(ck)
    yolo_model = build_task_model(device, pretrained=False, model_yaml=ck["model_yaml"])
    yolo_model.model.load_state_dict(ck["yolo_state"])
    film_manager = FiLMHookManager(yolo_model)
    film_manager.to(device)
    film_manager.load_state_dict(ck["film_state"])
    film_manager.task_embeddings = ck["task_embeddings"].to(device)
    film_manager.supported_tasks = ck.get("supported_tasks", [])
    film_manager.checkpoint_info = {"epoch": ck.get("epoch"), "dataset_id": ck.get("dataset_id"),
                                    "label_semantics": ck.get("label_semantics"),
                                    "format_version": ck.get("format_version"),
                                    "smoke": ck.get("settings", {}).get("smoke", False),
                                    "path": str(Path(checkpoint_path).resolve())}
    if film_manager.checkpoint_info['smoke']:
        print('SMOKE CHECKPOINT: these weights test execution only; they are not trained for accuracy.')
    film_manager.img_size = ck.get("settings", {}).get("img_size", 640)
    film_manager.register_hooks()

    yolo_model.model.eval()
    film_manager.eval()
    print(f"OK Loaded checkpoint (epoch {ck.get('epoch','?')}) from {checkpoint_path}")
    return yolo_model, film_manager


def resolve_task_embedding(task_text, task_id, task_embs, device):
    """Resolve a reference task by name or zero-based ID."""
    if task_id is not None:
        if not 0 <= task_id < len(TASK_NAMES):
            raise ValueError(f"Invalid task_id: {task_id}")
        return task_embs[task_id].unsqueeze(0), TASK_NAMES[task_id], task_id

    if task_text:
        name_lower = task_text.lower().strip()
        for i, name in enumerate(TASK_NAMES):
            if name.lower() == name_lower:
                return task_embs[i].unsqueeze(0), name, i
        raise ValueError(f"Unknown task {task_text!r}. Choose one of TASK_NAMES; arbitrary text is not trained.")

    raise ValueError("Provide --task, --task_id, or --all_tasks")


def restore_boxes(boxes, input_size, original_shape):
    """Undo square stretching (there is no letterbox padding)."""
    height, width = original_shape[:2]
    boxes[:, [0, 2]] *= width / input_size
    boxes[:, [1, 3]] *= height / input_size
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, width - 1)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, height - 1)
    return boxes.round()


@torch.no_grad()
def run_inference(image_path, checkpoint, task_ids=None, task_text=None,
                  conf_thresh=0.25, iou_thresh=0.45, img_size=None,
                  save_dir="./inference_out", top_k=1):
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not 0 <= conf_thresh <= 1 or not 0 <= iou_thresh <= 1:
        raise ValueError("Confidence and IoU must be between 0 and 1")
    if top_k < 0:
        raise ValueError("top_k must be nonnegative; zero keeps all preferred candidates")
    if img_size is not None and (img_size <= 0 or img_size % 32):
        raise ValueError("img_size must be a positive multiple of 32")
    print(f"Running on {device}")

    yolo_model, film_manager = load_model(checkpoint, device)
    try:
        task_embs = film_manager.task_embeddings
        img_size = img_size or film_manager.img_size

        orig_img = cv2.imread(image_path)
        if orig_img is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")

        img_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
        img_res = cv2.resize(img_rgb, (img_size, img_size))
        img_t   = torch.from_numpy(img_res).permute(2, 0, 1).float().div(255.0)
        img_t   = img_t.unsqueeze(0).to(device)  # [1, 3, H, W]

        output_img = orig_img.copy()
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        if task_ids is not None:
            if not task_ids or any(i < 0 or i >= len(TASK_NAMES) for i in task_ids):
                raise ValueError("Task IDs must be between 0 and 13 (reference order)")
            tasks_to_run = [(task_embs[i].unsqueeze(0), TASK_NAMES[i], i) for i in task_ids]
        elif task_text:
            emb, name, tid = resolve_task_embedding(task_text, None, task_embs, device)
            tasks_to_run = [(emb, name, tid)]
        else:
            raise ValueError("Provide task_ids or task_text")

        all_dets = []
        results_summary = []
        records = []

        for emb, task_name, task_id in tasks_to_run:
            if task_id not in film_manager.supported_tasks:
                results_summary.append(f"  Task [{task_id}] {task_name}: NOT TRAINED (no positive training coverage)")
                records.append({"task_id": task_id, "task": task_name, "status": "not_trained", "detections": []})
                continue
            film_manager.set_task_embedding(emb)
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            raw_out = yolo_model.model(img_t)  # eval: (pred_tensor, stats_dict)
            preds = raw_out[0] if isinstance(raw_out, tuple) else raw_out

            dets = task_nms(preds, task_id, conf_thresh, iou_thresh, max_det=50)[0]  # [N, 6] xyxy conf cls

            if device.type == "cuda":
                torch.cuda.synchronize()
            prediction_ms = (time.perf_counter() - started) * 1000
            dets = dets[dets[:, 4].argsort(descending=True)]
            if top_k:
                dets = dets[:top_k]
            if dets is not None and len(dets):
                dets[:, :4] = restore_boxes(dets[:, :4], img_size, orig_img.shape)
                output_img = draw_boxes(output_img, dets.cpu().numpy(), task_id, task_name, conf_thresh)
                all_dets.append((task_id, task_name, dets.cpu()))
                results_summary.append(f"  Task [{task_id:2d}] {task_name:<30s} -> {len(dets)} detection(s)")
            else:
                results_summary.append(f"  Task [{task_id:2d}] {task_name:<30s} -> NO OBJECT FOUND")
                if len(tasks_to_run) == 1:
                    output_img = draw_no_object_banner(output_img, task_id, task_name)

            records.append({"task_id": task_id, "task": task_name,
                            "status": "detected" if len(dets) else "no_object_found",
                            "detections": dets.cpu().tolist(),
                            "best_detection": dets[0].cpu().tolist() if len(dets) else None,
                            "reference_task_id": task_id + 1,
                            "score_semantics": "learned preferred-object detection confidence",
                            "prediction_ms": prediction_ms,
                            "timing_scope": "forward and NMS; excludes loading, preprocessing and drawing; no warmup",
                            "checkpoint": film_manager.checkpoint_info,
                            "film_layers": film_manager.describe(emb)})

        print("\n" + "=" * 60)
        print("  INFERENCE RESULTS")
        print("=" * 60)
        for line in results_summary:
            print(line)
        print("=" * 60)

        stem     = Path(image_path).stem
        suffix = "all" if len(tasks_to_run) > 1 else str(tasks_to_run[0][2])
        out_path = save_dir / f"{stem}_task_{suffix}.jpg"
        if not cv2.imwrite(str(out_path), output_img):
            raise OSError(f"Cannot save output: {out_path}")
        out_path.with_suffix(".json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(f"\nResult saved -> {out_path}")

        return all_dets

    finally:
        film_manager.remove_hooks()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DVCon Task-Aware YOLOv8n Inference")
    parser.add_argument("--image",      required=True, help="Input image path")
    parser.add_argument("--checkpoint", required=True, help="Path to best.pt checkpoint")
    task_group = parser.add_mutually_exclusive_group(required=True)
    task_group.add_argument("--task",       default=None,   help='Exact task name, e.g. "open bottle of beer"')
    task_group.add_argument("--task_id",    type=int,       default=None, help="Task ID 0-13 in reference order")
    task_group.add_argument("--all_tasks",  action="store_true", help="Run all active tasks")
    parser.add_argument("--conf",       type=float,     default=0.25)
    parser.add_argument("--iou",        type=float,     default=0.45)
    parser.add_argument("--top-k", type=int, default=1, help="1: most appropriate candidate (default); 0: all candidates")
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--save_dir",   default="./inference_out")
    args = parser.parse_args()

    if args.all_tasks:
        task_ids, task_text = list(range(len(TASK_NAMES))), None
    elif args.task_id is not None:
        task_ids, task_text = [args.task_id], None
    elif args.task:
        task_ids, task_text = None, args.task
    else:
        raise ValueError("Provide --task, --task_id, or --all_tasks")

    run_inference(image_path=args.image, checkpoint=args.checkpoint,
                  task_ids=task_ids, task_text=task_text,
                  conf_thresh=args.conf, iou_thresh=args.iou,
                  save_dir=args.save_dir, top_k=args.top_k, img_size=args.img_size)
