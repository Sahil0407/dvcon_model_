"""Prepare preferred-object supervision from official COCO-Tasks, never category rules."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

from configs.task_config import TASK_NAMES, PATHS, ROOT, DATASET_VERSION, ANNOTATION_COMMIT


def coco_bbox_to_yolo(bbox, width, height):
    if width <= 0 or height <= 0 or len(bbox) != 4 or not all(math.isfinite(v) for v in bbox):
        raise ValueError('Invalid image dimensions or bounding box')
    x, y, w, h = bbox
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width, x + w), min(height, y + h)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f'Degenerate box: {bbox}')
    return [(x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
            (x2 - x1) / width, (y2 - y1) / height]


def annotation_samples(data, task_id):
    """Only category_id=1 means preferred; COCO_category_id never defines a target."""
    images = {im['id']: im for im in data['images']}
    if len(images) != len(data['images']):
        raise ValueError('Duplicate image IDs')
    grouped = defaultdict(list)
    seen = set()
    for ann in data['annotations']:
        if ann['id'] in seen or ann['image_id'] not in images or ann['category_id'] not in (0, 1):
            raise ValueError('Invalid official annotation schema')
        seen.add(ann['id'])
        grouped[ann['image_id']].append(ann)
    samples = []
    for image_id, im in images.items():
        labels, rejected = [], []
        ignored_degenerate = 0
        for ann in grouped[image_id]:
            if ann['category_id'] == 0 and (ann['bbox'][2] <= 0 or ann['bbox'][3] <= 0):
                ignored_degenerate += 1
                continue
            box = coco_bbox_to_yolo(ann['bbox'], im['width'], im['height'])
            if ann['category_id'] == 1:
                labels.append([task_id, *box])
            else:
                rejected.append(box)
        samples.append({'image_id': image_id, 'task_id': task_id,
                        'width': im['width'], 'height': im['height'],
                        'source_file': im['file_name'], 'labels': labels,
                        'nonpreferred_boxes': rejected, 'ignored_degenerate_nonpreferred': ignored_degenerate})
    return samples


def is_validation(image_id, fraction=0.1, seed=42):
    # Global image assignment: the same image cannot train one task and validate another.
    value = int(hashlib.sha256(f'{seed}:{image_id}'.encode()).hexdigest()[:16], 16)
    return value / 2**64 < fraction


def image_index(root):
    index = {}
    for path in sorted(Path(root).rglob('*.jpg')):
        try:
            image_id = int(path.stem.rsplit('_', 1)[-1])
        except ValueError:
            continue
        index.setdefault(image_id, path.resolve())
    return index


def prepare(annotations=PATHS['annotations'], image_root=PATHS['image_root'],
            output=PATHS['prepared'], val_fraction=0.1, seed=42):
    if not 0 < val_fraction < 1:
        raise ValueError('Validation fraction must be between 0 and 1')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    index = image_index(image_root)
    splits = {'train': [], 'val': [], 'test': []}
    checksums, missing = {}, {}
    for task in range(len(TASK_NAMES)):
        for source_split in ('train', 'test'):
            path = Path(annotations) / f'task_{task + 1}_{source_split}.json'
            if not path.exists():
                raise FileNotFoundError(f'{path}: run python download_coco_tasks.py first')
            raw = path.read_bytes()
            checksums[path.name] = hashlib.sha256(raw).hexdigest()
            data = json.loads(raw)
            for sample in annotation_samples(data, task):
                image_id = sample['image_id']
                if image_id not in index:
                    missing[image_id] = sample['source_file']
                    continue
                path = index[image_id]
                sample['image'] = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
                split = 'test' if source_split == 'test' else ('val' if is_validation(image_id, val_fraction, seed) else 'train')
                splits[split].append(sample)
        print(f'Read task {task}: {TASK_NAMES[task]}', flush=True)
    if missing:
        report = output / 'missing_images.json'
        report.write_text(json.dumps(missing, indent=2))
        raise FileNotFoundError(f'{len(missing)} COCO images missing; see {report}. No new manifests written.')
    ids = {split: {s['image_id'] for s in samples} for split, samples in splits.items()}
    if ids['train'] & ids['val'] or ids['train'] & ids['test'] or ids['val'] & ids['test']:
        raise ValueError('Image leakage across splits')
    source = Path(annotations).parent / 'source.json'
    if source.exists():
        provenance = json.loads(source.read_text())
        if provenance['commit'] != ANNOTATION_COMMIT:
            raise ValueError('Wrong annotation revision')
        for name, digest in checksums.items():
            if provenance['sha256']['annotations/' + name] != digest:
                raise ValueError(f'Annotation checksum changed: {name}')
    dataset_id = hashlib.sha256(json.dumps({'checksums': checksums, 'seed': seed, 'val_fraction': val_fraction}, sort_keys=True).encode()).hexdigest()
    metadata = {'dataset_version': DATASET_VERSION, 'dataset_id': dataset_id,
                'task_names': TASK_NAMES, 'source_commit': ANNOTATION_COMMIT,
                'seed': seed, 'val_fraction': val_fraction, 'annotation_sha256': checksums}
    summary = {}
    for split, samples in splits.items():
        counts = {}
        for tid, name in enumerate(TASK_NAMES):
            rows = [s for s in samples if s['task_id'] == tid]
            positives = sum(bool(s['labels']) for s in rows)
            if not positives:
                raise ValueError(f'No preferred-object positives for task {tid} in {split}')
            counts[str(tid)] = {'task': name, 'pairs': len(rows), 'positive_pairs': positives,
                                'negative_pairs': len(rows) - positives,
                                'preferred_boxes': sum(len(s['labels']) for s in rows)}
        payload = {**metadata, 'split': split, 'samples': samples}
        temp = output / f'{split}.json.partial'
        temp.write_text(json.dumps(payload, separators=(',', ':')), encoding='utf-8')
        temp.replace(output / f'{split}.json')
        summary[split] = {'unique_images': len(ids[split]), 'pairs': len(samples), 'tasks': counts,
                          'ignored_degenerate_nonpreferred': sum(s['ignored_degenerate_nonpreferred'] for s in samples)}
        print(f'{split}: {len(samples)} image/task pairs, {len(ids[split])} images', flush=True)
    (output / 'summary.json').write_text(json.dumps({**metadata, 'splits': summary}, indent=2))
    print('All 14 tasks covered. Official test images excluded from training and validation.')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--annotations', default=PATHS['annotations'])
    parser.add_argument('--image-root', default=PATHS['image_root'])
    parser.add_argument('--output', default=PATHS['prepared'])
    parser.add_argument('--val-fraction', type=float, default=0.1)
    args = parser.parse_args()
    prepare(args.annotations, args.image_root, args.output, args.val_fraction)
