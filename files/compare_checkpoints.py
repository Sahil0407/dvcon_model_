"""Compare existing checkpoints only on validation data, with confidence sweeps."""
import argparse
import json
from pathlib import Path
import torch
from inference import load_model
from utils.task_dataset import make_loader
from utils.evaluation import evaluate_loader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoints', nargs='+')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--output', default='runs/diagnostics/checkpoint_comparison.json')
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results = []
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for path in args.checkpoints:
        yolo, film = load_model(path, device)
        try:
            loader = make_loader('val', 8, args.workers, film.img_size)
            if film.checkpoint_info['dataset_id'] != loader.dataset.dataset_id:
                raise ValueError('Dataset mismatch')
            report = evaluate_loader(yolo, film, film.task_embeddings, loader, device)
            report.update(checkpoint=path, epoch=film.checkpoint_info['epoch'], split='val')
            results.append(report)
            output.write_text(json.dumps(results, indent=2))
            print(path, 'mAP', report['map'], 'at .25', report['confidence_sweep']['0.25'], flush=True)
        finally:
            film.remove_hooks()
    print(f'Saved validation comparison: {output}')


if __name__ == '__main__':
    main()
