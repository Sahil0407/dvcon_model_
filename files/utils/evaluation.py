"""Evaluation of preferred-object detection, including negative task/image pairs."""
import time
import torch
from torchvision.ops import box_iou
from torchmetrics.detection import MeanAveragePrecision
from utils.postprocess import task_nms, batch_task_ids
from configs.task_config import TASK_NAMES


def loss_batch(labels_list, device, conditional=False):
    rows = []
    for index, labels in enumerate(labels_list):
        if labels.numel():
            labels = labels.to(device)
            rows.append(torch.cat([torch.full((len(labels), 1), index, device=device), labels], 1))
    targets = torch.cat(rows) if rows else torch.zeros(0, 6, device=device)
    # The task belongs in FiLM; the conditional detector predicts preferred/not preferred.
    classes = torch.zeros_like(targets[:, 1:2]) if conditional else targets[:, 1:2]
    return {'batch_idx': targets[:, 0].long(), 'cls': classes, 'bboxes': targets[:, 2:]}


def labels_xyxy(labels, size):
    if not labels.numel():
        return torch.zeros(0, 4)
    c, wh = labels[:, 1:3], labels[:, 3:5]
    return torch.cat([c - wh / 2, c + wh / 2], 1) * size


def detection_counts(dets, boxes, threshold):
    """Greedy one-to-one matching at IoU 0.5, sorted by learned confidence."""
    dets = dets[dets[:, 4] >= threshold]
    dets = dets[dets[:, 4].argsort(descending=True)]
    hits = 0
    if len(dets) and len(boxes):
        overlaps = box_iou(dets[:, :4], boxes)
        matched = torch.zeros(len(boxes), dtype=torch.bool)
        for row in overlaps:
            scores = row.clone()
            scores[matched] = -1
            value, index = scores.max(0)
            if value >= 0.5:
                matched[index] = True
                hits += 1
    return hits, len(dets) - hits, len(boxes) - hits


def summarize_counts(counts):
    tp, fp, fn = counts
    precision = tp / (tp + fp) if tp + fp else 0.
    recall = tp / (tp + fn) if tp + fn else 0.
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': precision, 'recall': recall,
            'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.}


@torch.no_grad()
def evaluate_loader(yolo, film, embeddings, loader, device, criterion=None, confidence=0.25):
    yolo.model.eval()
    film.eval()
    metric = MeanAveragePrecision(class_metrics=True)
    counters = {t: {'positive_images': 0, 'top1_hits': 0, 'negative_images': 0,
                    'correct_abstentions': 0, 'images': 0} for t in range(len(TASK_NAMES))}
    thresholds = (0.05, 0.1, 0.2, 0.25, 0.35, 0.5, 0.75)
    sweep = {t: {threshold: [0, 0, 0] for threshold in thresholds} for t in range(len(TASK_NAMES))}
    total_loss, count = 0., 0
    start = time.perf_counter()
    for images, labels, task_ids in loader:
        images = images.to(device, non_blocking=True)
        ids = batch_task_ids(task_ids, len(images), device)
        film.set_task_embedding(embeddings[ids])
        raw = yolo.model(images)
        if criterion is not None:
            loss, _ = criterion(raw, loss_batch(labels, device, conditional=yolo.model.model[-1].nc == 1))
            if not torch.isfinite(loss).all():
                raise FloatingPointError('Nonfinite validation loss')
            total_loss += loss.sum().item()
        predictions = raw[0] if isinstance(raw, tuple) else raw
        dets = task_nms(predictions, ids)
        preds, targets = [], []
        for det, gt, tid in zip(dets, labels, ids.cpu().tolist()):
            det = det.cpu()
            boxes = labels_xyxy(gt, images.shape[-1])
            for threshold in thresholds:
                counts_at_threshold = detection_counts(det, boxes, threshold)
                sweep[tid][threshold] = [a + b for a, b in zip(sweep[tid][threshold], counts_at_threshold)]
            preds.append({'boxes': det[:, :4], 'scores': det[:, 4], 'labels': det[:, 5].long()})
            targets.append({'boxes': boxes, 'labels': gt[:, 0].long()})
            c = counters[tid]
            c['images'] += 1
            accepted = det[det[:, 4] >= confidence]
            accepted = accepted[accepted[:, 4].argsort(descending=True)]
            if len(boxes):
                c['positive_images'] += 1
                if len(accepted) and box_iou(accepted[:1, :4], boxes).max().item() >= 0.5:
                    c['top1_hits'] += 1
            else:
                c['negative_images'] += 1
                c['correct_abstentions'] += int(len(accepted) == 0)
        metric.update(preds, targets)
        count += len(images)
    result = metric.compute()
    task_maps = {int(t): (float(ap), float(ar)) for t, ap, ar in zip(
        result['classes'].reshape(-1), result['map_per_class'].reshape(-1), result['mar_100_per_class'].reshape(-1))}
    for tid, c in counters.items():
        c['task'] = TASK_NAMES[tid]
        c['confidence_sweep'] = {str(th): summarize_counts(v) for th, v in sweep[tid].items()}
        c['map'], c['mar100'] = task_maps.get(tid, (None, None))
        c['top1_success_at_iou50'] = c['top1_hits'] / c['positive_images'] if c['positive_images'] else None
        c['negative_abstention_rate'] = c['correct_abstentions'] / c['negative_images'] if c['negative_images'] else None
    overall_sweep = {str(th): summarize_counts([sum(sweep[t][th][i] for t in sweep) for i in range(3)]) for th in thresholds}
    return {'confidence_sweep': overall_sweep, 'val_loss': total_loss / count if criterion else None,
            'map50': float(result['map_50']), 'map': float(result['map']),
            'mar100': float(result['mar_100']), 'tasks': counters,
            'confidence_for_selection_metrics': confidence, 'images': count,
            'evaluation_seconds': time.perf_counter() - start}
