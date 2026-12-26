"""Deliberately memorize a small TRAINING subset to test learnability, not generalization."""
import argparse
import json
from pathlib import Path
import random
import numpy as np
import torch
from ultralytics.utils.loss import v8DetectionLoss
from configs.task_config import PATHS
from models.task_model import build_task_model
from models.film_injection import FiLMHookManager
from utils.task_dataset import TaskAwareCOCODataset
from utils.task_embeddings import load_task_embeddings
from utils.evaluation import loss_batch, evaluate_loader
from utils.training_policy import build_optimizer, configure_phase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--output', default='runs/diagnostics/conditional_overfit_check.json')
    parser.add_argument('--phase-epoch', type=int, default=55, help='51+ checks full fine-tuning; 1-20 checks FiLM only')
    args = parser.parse_args()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds = TaskAwareCOCODataset(Path(PATHS['prepared']) / 'train.json', 320, augment=False)
    # Opposite labels for the SAME image force the network to use task input.
    # Pick one positive/negative pair in each direction, from training only.
    tasks = (2, 9)  # place flowers / serve wine
    candidates = {t: {row['image_id']: i for i, row in enumerate(ds.samples)
                      if row['task_id'] == t and len(row['labels']) <= 3
                      and all(box[3] * box[4] >= .01 for box in row['labels'])} for t in tasks}
    shared = sorted(set(candidates[tasks[0]]) & set(candidates[tasks[1]]))
    image_ids = []
    for positive_task, negative_task in (tasks, tuple(reversed(tasks))):
        choices = [iid for iid in shared
                   if ds.samples[candidates[positive_task][iid]]['labels']
                   and not ds.samples[candidates[negative_task][iid]]['labels']]
        if not choices:
            raise ValueError('Need opposite positive/negative task labels on shared training images')
        image_ids.append(choices[0])
    batches = []
    for tid in tasks:
        rows = [ds[candidates[tid][iid]] for iid in image_ids]
        batches.append((torch.stack([r[0] for r in rows]), [r[1] for r in rows], tid))
    yolo = build_task_model(device)
    film = FiLMHookManager(yolo).to(device); film.register_hooks()
    embeddings = load_task_embeddings(device=str(device))
    optimizer = build_optimizer(yolo, film)
    criterion = v8DetectionLoss(yolo.model)
    history = []
    try:
        for step in range(args.steps):
            configure_phase(yolo, optimizer, args.phase_epoch, 100)
            film.train()
            images, labels, tid = batches[step % len(batches)]
            images = images.to(device)
            film.set_task_embedding(embeddings[tid:tid + 1].expand(len(images), -1))
            optimizer.zero_grad(set_to_none=True)
            loss, _ = criterion(yolo.model(images), loss_batch(labels, device, conditional=True))
            loss = loss.sum() / len(images)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite overfit loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g['params']],10., error_if_nonfinite=True)
            optimizer.step()
            if (step + 1) % 100 == 0:
                history.append({'step': step + 1, 'loss': loss.item()})
                print('overfit step', step + 1, 'loss/image', round(loss.item(), 4), flush=True)
        metrics = evaluate_loader(yolo, film, embeddings, batches, device, criterion)
        high = metrics['confidence_sweep']['0.5']
        wrong_embeddings = embeddings.clone()
        wrong_embeddings[tasks[0]] = embeddings[tasks[1]]
        wrong_embeddings[tasks[1]] = embeddings[tasks[0]]
        wrong_metrics = evaluate_loader(yolo, film, wrong_embeddings, batches, device, criterion)
        wrong_f1 = wrong_metrics['confidence_sweep']['0.5']['f1']
        passed = high['precision'] >= .8 and high['recall'] >= .8 and high['f1'] > wrong_f1 + .2
        report = {'purpose': 'training-set memorization only; NOT validation accuracy', 'passed': passed,
                  'steps': args.steps, 'phase_epoch': args.phase_epoch, 'image_ids': image_ids, 'task_ids': tasks, 'history': history, 'metrics': metrics,
                  'wrong_task_f1_at_05': wrong_f1, 'task_conditioning_margin': high['f1'] - wrong_f1}
        output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2))
        print('Overfit check passed:', passed, '; at confidence 0.5:', high, flush=True)
        if not passed:
            raise RuntimeError(f'Overfit check did not meet its criterion; inspect {output}')
    finally:
        film.remove_hooks()


if __name__ == '__main__':
    main()
