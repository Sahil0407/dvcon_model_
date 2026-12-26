"""Evaluate a checkpoint on held-out preferred-object annotations."""
import argparse
import json
from pathlib import Path
import torch
from inference import load_model
from utils.task_dataset import make_loader
from utils.evaluation import evaluate_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    if not 0 <= args.conf <= 1:
        raise ValueError('Confidence must be in [0,1]')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    yolo, film = load_model(args.checkpoint, device)
    try:
        loader = make_loader(args.split, args.batch_size, args.workers, film.img_size)
        if loader.dataset.dataset_id != film.checkpoint_info['dataset_id']:
            raise ValueError('Checkpoint and evaluation dataset versions differ')
        metrics = evaluate_loader(yolo, film, film.task_embeddings, loader, device, confidence=args.conf)
        metrics.update(split=args.split, checkpoint=str(Path(args.checkpoint).resolve()),
                       dataset_id=loader.dataset.dataset_id)
        output = Path(args.output) if args.output else Path(args.checkpoint).parent / f'{args.split}_metrics.json'
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(metrics, indent=2))
        print(f'mAP50={metrics["map50"]:.4f}, mAP={metrics["map"]:.4f}; saved {output}')
    finally:
        film.remove_hooks()


if __name__ == '__main__':
    main()
