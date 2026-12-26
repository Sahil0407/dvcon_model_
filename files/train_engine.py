"""Train a 14-task FiLM YOLO on official human-preferred object annotations."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch
from ultralytics.utils.loss import v8DetectionLoss

from configs.task_config import MODEL_CONFIG, PATHS, ROOT, TASK_NAMES
from models.task_model import build_task_model, checkpoint_metadata, validate_checkpoint
from models.film_injection import FiLMHookManager
from utils.task_dataset import build_dataloaders
from utils.task_embeddings import generate_task_embeddings, load_task_embeddings
from utils.evaluation import evaluate_loader, loss_batch
from utils.postprocess import batch_task_ids
from utils.reporting import append_metrics_csv
from utils.training_policy import (RECIPE_VERSION, FULL_START, MIN_FULL_EPOCHS, build_optimizer,
                                   configure_phase, new_selection_state, update_selection, should_stop)

_shutdown_requested = False


def request_shutdown(signum, frame):
    global _shutdown_requested
    _shutdown_requested = True
    print('Stopping after the current training batch; saving last.pt.', flush=True)


def atomic_save(payload, path):
    path = Path(path)
    temp = path.with_suffix('.partial')
    torch.save(payload, temp)
    temp.replace(path)


def make_checkpoint(yolo, film, optimizer, embeddings, epoch, completed, selection,
                    run_dir, settings, loader):
    return {**checkpoint_metadata(yolo, embeddings), 'epoch': epoch, 'epoch_complete': completed,
            'yolo_state': yolo.model.state_dict(), 'film_state': film.state_dict(),
            'optimizer': optimizer.state_dict(), 'selection_state': dict(selection),
            'checkpoint_selection': 'best.pt uses validation mAP50:95',
            'run_dir': str(run_dir), 'settings': settings, 'rng_state': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            'numpy_rng': np.random.get_state(), 'python_rng': random.getstate(),
            'loader_rng': loader.generator.get_state()}


def train(resume_path=None, epochs=None, batch_size=None, workers=None, img_size=None, smoke=False, device=None, early_stopping=None, accumulate=None):
    global _shutdown_requested
    _shutdown_requested = False
    signal.signal(signal.SIGINT, request_shutdown)
    signal.signal(signal.SIGTERM, request_shutdown)
    settings = dict(MODEL_CONFIG)
    settings['recipe_version'] = RECIPE_VERSION
    for key, value in [('epochs', epochs), ('batch_size', batch_size), ('workers', workers), ('img_size', img_size), ('device', device), ('early_stopping', early_stopping), ('accumulate', accumulate)]:
        if value is not None:
            settings[key] = value
    if smoke:
        settings.update(epochs=epochs if epochs is not None else 1, batch_size=2,
                        workers=workers if workers is not None else 0, img_size=128)
    if settings['epochs'] < 1 or settings['batch_size'] < 1 or settings['workers'] < 0 or settings['img_size'] < 32 or settings['img_size'] % 32:
        raise ValueError('Invalid epochs, batch size, workers or image size (must be a multiple of 32)')
    if settings['accumulate'] < 1:
        raise ValueError('accumulate must be positive')
    if not smoke and settings['epochs'] < FULL_START + MIN_FULL_EPOCHS - 1:
        raise ValueError(f'Use at least {FULL_START + MIN_FULL_EPOCHS - 1} epochs to include {MIN_FULL_EPOCHS} full-fine-tuning epochs; --smoke is for short tests.')
    settings['smoke'] = smoke
    device = torch.device(settings['device'] if torch.cuda.is_available() or settings['device'] == 'cpu' else 'cpu')
    random.seed(settings['seed']); np.random.seed(settings['seed']); torch.manual_seed(settings['seed'])
    train_loader, val_loader = build_dataloaders(settings['batch_size'], settings['workers'], settings['img_size'], smoke, settings['seed'])
    if train_loader.dataset.dataset_id != val_loader.dataset.dataset_id:
        raise ValueError('Training and validation dataset IDs differ')
    supported = sorted({s['task_id'] for s in train_loader.dataset.samples if s['labels']})
    if supported != list(range(len(TASK_NAMES))):
        raise ValueError('All 14 tasks require positive training examples')
    ck = torch.load(resume_path, map_location='cpu', weights_only=False) if resume_path else None
    if ck:
        validate_checkpoint(ck)
        if ck['format_version'] != 4 or ck['settings'].get('recipe_version') != RECIPE_VERSION:
            raise ValueError('Old training recipe: start a fresh run; old inference checkpoints remain usable.')
        if ck['dataset_id'] != train_loader.dataset.dataset_id:
            raise ValueError('Resume dataset differs from checkpoint')
        for key in ('img_size', 'batch_size', 'seed', 'smoke', 'accumulate', 'early_stopping', 'epochs'):
            if ck['settings'][key] != settings[key]:
                raise ValueError(f'Resume setting mismatch: {key}')
        embeddings = ck['task_embeddings'].to(device)
    else:
        if not Path(PATHS['task_embeddings']).exists():
            generate_task_embeddings()
        embeddings = load_task_embeddings(device=str(device))
    yolo = build_task_model(device, pretrained=ck is None, model_yaml=ck['model_yaml'] if ck else None)
    yolo.supported_tasks, yolo.dataset_id = supported, train_loader.dataset.dataset_id
    film = FiLMHookManager(yolo).to(device)
    film.register_hooks()
    optimizer = build_optimizer(yolo, film)
    parameters = [p for group in optimizer.param_groups for p in group['params']]
    selection, start_epoch = new_selection_state(), 1
    run_dir = Path(PATHS['output']) / (('smoke_' if smoke else 'run_') + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    if ck:
        yolo.model.load_state_dict(ck['yolo_state']); film.load_state_dict(ck['film_state'])
        optimizer.load_state_dict(ck['optimizer'])
        selection = {**new_selection_state(), **ck['selection_state']}
        start_epoch = ck['epoch'] + int(ck['epoch_complete'])
        resume_dir = Path(resume_path).resolve().parent
        run_dir = resume_dir.parent if resume_dir.name == 'checkpoints' else resume_dir
        torch.set_rng_state(ck['rng_state'])
        random.setstate(ck['python_rng']); np.random.set_state(ck['numpy_rng'])
        train_loader.generator.set_state(ck['loader_rng'])
        if ck['cuda_rng'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ck['cuda_rng'])
        if not ck['epoch_complete']:
            print('Interrupted epoch restarts with new augmentations; exact batch replay is not promised.')
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'checkpoints').mkdir(exist_ok=True)
    code_files = ['train.py', 'train_engine.py', 'inference.py', 'prepare_dataset.py', 'configs/task_config.py',
                  'models/task_model.py', 'models/film_injection.py', 'utils/task_dataset.py', 'utils/evaluation.py',
                  'utils/training_policy.py', 'utils/postprocess.py', 'utils/reporting.py']
    provenance = {'settings': settings, 'dataset_id': yolo.dataset_id, 'task_names': TASK_NAMES,
                  'code_sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in code_files}}
    (run_dir / ('resume_config.json' if ck else 'run_config.json')).write_text(json.dumps(provenance, indent=2))
    criterion = v8DetectionLoss(yolo.model)
    print(f'Run: {run_dir}\nDevice: {device}\nTrain pairs: {len(train_loader.dataset)}; validation pairs: {len(val_loader.dataset)}', flush=True)
    print('Phases: 1-20 FiLM only; 21-50 FiLM + neck; 51+ full fine-tuning. Hooks: 15/18/21.', flush=True)
    print(f'Full fine-tuning starts at epoch {FULL_START}; early stopping: {settings["early_stopping"]}; checkpoint interval: 10 epochs', flush=True)
    if smoke:
        print('SMOKE TEST ONLY: limited data, not production training.', flush=True)
    try:
        for epoch in range(start_epoch, settings['epochs'] + 1):
            if should_stop(selection, settings):
                print('Saved run has already reached early stopping.'); break
            phase = configure_phase(yolo, optimizer, epoch, settings['epochs'])
            film.train()
            train_loader.batch_sampler.set_epoch(epoch)
            start, total, count = time.perf_counter(), 0., 0
            optimizer.zero_grad(set_to_none=True)
            accumulation_images = 0
            for batch_idx, (images, labels, task_ids) in enumerate(train_loader):
                images = images.to(device, non_blocking=True)
                ids = batch_task_ids(task_ids, len(images), device)
                film.set_task_embedding(embeddings[ids])
                loss, _ = criterion(yolo.model(images), loss_batch(labels, device, conditional=True))
                loss = loss.sum()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite training loss at epoch {epoch}, batch {batch_idx}')
                loss.backward()
                accumulation_images += len(images)
                if ((batch_idx + 1) % settings['accumulate'] == 0
                        or batch_idx + 1 == len(train_loader) or _shutdown_requested):
                    # Loss is batch-summed: normalize accumulated gradients per image.
                    for parameter in parameters:
                        if parameter.grad is not None:
                            parameter.grad.div_(accumulation_images)
                    torch.nn.utils.clip_grad_norm_(parameters, 10., error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    accumulation_images = 0
                total += loss.item(); count += len(images)
                if batch_idx % 50 == 0:
                    elapsed = time.perf_counter() - start
                    remaining = elapsed / (batch_idx + 1) * (len(train_loader) - batch_idx - 1)
                    print(f'Epoch {epoch}/{settings["epochs"]} phase {phase} batch {batch_idx + 1}/{len(train_loader)} '
                          f'tasks {sorted(set(ids.cpu().tolist()))} loss/image {loss.item()/len(images):.4f} train ETA {remaining/60:.1f} min', flush=True)
                if _shutdown_requested:
                    atomic_save(make_checkpoint(yolo, film, optimizer, embeddings, epoch, False, selection,
                                                run_dir, settings, train_loader), run_dir / 'last.pt')
                    print(f'Interrupted checkpoint: {run_dir / "last.pt"}')
                    return str(run_dir / 'last.pt')
            metrics = evaluate_loader(yolo, film, embeddings, val_loader, device, criterion)
            confidence_improved = metrics['confidence_sweep']['0.5']['f1'] > selection['best_confidence_f1']
            loss_improved, map_improved, full_improved = update_selection(selection, metrics, epoch, phase)
            report = {'epoch': epoch, 'phase': phase, 'train_loss': total/count, **metrics,
                      'epoch_seconds': time.perf_counter() - start, **selection, 'smoke': smoke,
                      'learning_rates': {g['stage']: g['lr'] for g in optimizer.param_groups},
                      'early_stopping_enabled': settings['early_stopping'],
                      'effective_batch_size': settings['batch_size'] * settings['accumulate']}
            with (run_dir / 'metrics.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(report) + '\n')
            append_metrics_csv(run_dir, report)
            print(f'Epoch {epoch}: train={total/count:.4f} val={metrics["val_loss"]:.4f} '
                  f'mAP50={metrics["map50"]:.4f} mAP={metrics["map"]:.4f} '
                  f'time={report["epoch_seconds"]/60:.1f} min; full epochs={selection["full_epochs_completed"]}; '
                  f'best mAP epoch={selection["best_map_epoch"]}; early stopping={settings["early_stopping"]}', flush=True)
            payload = make_checkpoint(yolo, film, optimizer, embeddings, epoch, True, selection,
                                      run_dir, settings, train_loader)
            payload['metrics'] = report
            atomic_save(payload, run_dir / 'last.pt')
            if map_improved:
                atomic_save(payload, run_dir / 'best.pt')
            if confidence_improved:
                atomic_save(payload, run_dir / 'best_confidence.pt')
            if loss_improved:
                atomic_save(payload, run_dir / 'best_loss.pt')
            if full_improved:
                atomic_save(payload, run_dir / 'best_full.pt')
            if epoch % settings['save_period'] == 0:
                atomic_save(payload, run_dir / 'checkpoints' / f'epoch_{epoch:04d}.pt')
            if _shutdown_requested or should_stop(selection, settings):
                break
    finally:
        film.remove_hooks()
    print(f'Best checkpoint: {run_dir / "best.pt"}')
    return str(run_dir / 'best.pt')
