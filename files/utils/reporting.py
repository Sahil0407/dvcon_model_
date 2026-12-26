"""Small, inspectable CSV views of per-epoch JSON metrics."""
import csv
from pathlib import Path


def append_metrics_csv(run_dir, report):
    run_dir = Path(run_dir)
    confidence = report['confidence_sweep']['0.25']
    row = {key: report[key] for key in ('epoch', 'phase', 'train_loss', 'val_loss', 'map50', 'map', 'epoch_seconds')}
    row.update({f'{key}_at_025': confidence[key] for key in ('precision', 'recall', 'f1')})
    _append(run_dir / 'metrics.csv', [row])
    task_rows = []
    for tid, values in report['tasks'].items():
        task_row = {'epoch': report['epoch'], 'task_id': tid, 'task': values['task'], 'map': values['map'],
                    'top1_success': values['top1_success_at_iou50'],
                    'negative_abstention_rate': values['negative_abstention_rate']}
        task_row.update({f'{key}_at_025': values['confidence_sweep']['0.25'][key]
                         for key in ('tp', 'fp', 'fn', 'precision', 'recall', 'f1')})
        task_rows.append(task_row)
    _append(run_dir / 'task_metrics.csv', task_rows)


def _append(path, rows):
    header = not path.exists() or path.stat().st_size == 0
    with path.open('a', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if header:
            writer.writeheader()
        writer.writerows(rows)
