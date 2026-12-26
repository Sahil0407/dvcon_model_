"""Postprocess only the requested task, without changing its learned confidence."""
from ultralytics.utils.nms import non_max_suppression
import torch
from configs.task_config import TASK_NAMES


def batch_task_ids(task_ids, batch_size, device='cpu'):
    ids = torch.as_tensor(task_ids, dtype=torch.long, device=device).reshape(-1)
    if ids.numel() == 1:
        ids = ids.expand(batch_size)
    if ids.numel() != batch_size or ((ids < 0) | (ids >= len(TASK_NAMES))).any():
        raise ValueError('Expected one valid task ID per image')
    return ids


def task_nms(predictions, task_id, conf=0.001, iou=0.5, max_det=100):
    if predictions.ndim != 3 or predictions.shape[1] not in (5, 4 + len(TASK_NAMES)):
        raise ValueError('Expected decoded conditional or legacy task predictions')
    ids = batch_task_ids(task_id, len(predictions), predictions.device)
    if predictions.shape[1] == 5:
        selected = predictions.clone()
    else:
        # Legacy checkpoints: select the requested score BEFORE class-agnostic NMS.
        scores = predictions[torch.arange(len(predictions), device=predictions.device), 4 + ids]
        selected = torch.cat((predictions[:, :4], scores.unsqueeze(1)), dim=1)
    result = non_max_suppression(selected, conf_thres=conf, iou_thres=iou,
                                 nc=1, max_det=max_det)
    for det, tid in zip(result, ids):
        det[:, 5] = tid
    return result
