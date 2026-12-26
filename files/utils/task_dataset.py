"""Load preferred-object manifests with mixed-task training and grouped evaluation."""
from collections import defaultdict
import json
import math
from pathlib import Path
import random

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from torchvision import transforms as T

from configs.task_config import TASK_NAMES, ROOT, DATASET_VERSION, PATHS


class TaskAwareCOCODataset(Dataset):
    def __init__(self, manifest, img_size=640, augment=False, smoke=False):
        self.manifest = Path(manifest)
        payload = json.loads(self.manifest.read_text(encoding='utf-8'))
        if payload['dataset_version'] != DATASET_VERSION or payload['task_names'] != TASK_NAMES:
            raise ValueError('Dataset/task version mismatch; run prepare_dataset.py')
        self.dataset_id = payload['dataset_id']
        self.split = payload['split']
        self.img_size, self.augment = img_size, augment
        self.samples = payload['samples']
        if smoke:
            selected = []
            for tid in range(len(TASK_NAMES)):
                rows = [s for s in self.samples if s['task_id'] == tid]
                selected.extend([s for s in rows if s['labels']][:2])
                selected.extend([s for s in rows if not s['labels']][:1])
            self.samples = selected
        self.task_to_indices = defaultdict(list)
        self.positive_indices = []
        for idx, sample in enumerate(self.samples):
            tid = sample['task_id']
            if not 0 <= tid < len(TASK_NAMES):
                raise ValueError('Invalid task ID in manifest')
            labels = torch.tensor(sample['labels'], dtype=torch.float32).reshape(-1, 5)
            if labels.numel() and (not torch.isfinite(labels).all() or (labels[:, 0] != tid).any()
                    or (labels[:, 1:] < 0).any() or (labels[:, 1:] > 1).any() or (labels[:, 3:] <= 0).any()):
                raise ValueError(f'Invalid labels for image {sample["image_id"]}, task {tid}')
            self.task_to_indices[tid].append(idx)
            if labels.numel():
                self.positive_indices.append(idx)
        if not self.samples:
            raise ValueError('Empty dataset')
        self.transform = T.Compose(([T.ColorJitter(0.3, 0.3, 0.2, 0.05)] if augment else []) +
                                   [T.Resize((img_size, img_size)), T.ToTensor()])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        path = ROOT / sample['image']
        with Image.open(path) as source:
            image = source.convert('RGB')
        if image.size != (sample['width'], sample['height']):
            raise ValueError(f'Image dimensions disagree with annotations: {path}')
        labels = torch.tensor(sample['labels'], dtype=torch.float32).reshape(-1, 5)
        if self.augment and random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            labels[:, 1] = 1 - labels[:, 1]
        return self.transform(image), labels, sample['task_id']


class TaskGroupedBatchSampler(Sampler):
    def __init__(self, task_to_indices, batch_size, drop_last=False, shuffle=True, seed=42):
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        self.task_to_indices = {t: list(v) for t, v in task_to_indices.items()}
        self.batch_size, self.drop_last = batch_size, drop_last
        self.shuffle, self.seed, self.epoch = shuffle, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        batches = []
        for tid in sorted(self.task_to_indices):
            indices = self.task_to_indices[tid].copy()
            if self.shuffle:
                rng.shuffle(indices)
            for offset in range(0, len(indices), self.batch_size):
                batch = indices[offset:offset + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    batches.append(batch)
        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return sum(len(v) // self.batch_size if self.drop_last else math.ceil(len(v) / self.batch_size)
                   for v in self.task_to_indices.values())


class MixedTaskBatchSampler(Sampler):
    """Visit every pair once, mixing tasks and spreading positives across batches.

    One positive is reserved for each batch, including the final partial batch,
    when there are enough positives. Otherwise as many distinct batches as
    possible receive a positive; all remaining negative examples are retained.
    In particular, batch size one necessarily leaves each negative on its own.
    There is no oversampling, dropping, or change to task/positive frequencies.
    """
    def __init__(self, task_to_indices, positive_indices, batch_size, shuffle=True, seed=42):
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        indices = [index for task in sorted(task_to_indices) for index in task_to_indices[task]]
        if len(set(indices)) != len(indices):
            raise ValueError('Dataset indices must occur exactly once across tasks')
        positives = list(positive_indices)
        if len(set(positives)) != len(positives) or not set(positives).issubset(indices):
            raise ValueError('Positive indices must be unique dataset indices')
        positive_set = set(positives)
        self.positive_indices = positives
        self.negative_indices = [index for index in indices if index not in positive_set]
        self.size, self.batch_size = len(indices), batch_size
        self.shuffle, self.seed, self.epoch = shuffle, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return math.ceil(self.size / self.batch_size)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        positives = self.positive_indices.copy()
        negatives = self.negative_indices.copy()
        if self.shuffle:
            rng.shuffle(positives)
            rng.shuffle(negatives)
        batches = [[] for _ in range(len(self))]
        batch_order = list(range(len(batches)))
        if self.shuffle:
            rng.shuffle(batch_order)
        reserved = min(len(positives), len(batches))
        for index, batch_index in zip(positives[:reserved], batch_order):
            batches[batch_index].append(index)
        remaining = positives[reserved:] + negatives
        if self.shuffle:
            rng.shuffle(remaining)
        offset = 0
        for batch_index, batch in enumerate(batches):
            capacity = min(self.batch_size, self.size - batch_index * self.batch_size)
            needed = capacity - len(batch)
            batch.extend(remaining[offset:offset + needed])
            offset += needed
            if self.shuffle:
                rng.shuffle(batch)
        return iter(batches)


def collate_fn(batch):
    images, labels, tids = zip(*batch)
    if len(set(tids)) != 1:
        raise ValueError('Batch contains multiple tasks')
    return torch.stack(images), list(labels), tids[0]


def collate_mixed_fn(batch):
    """Keep each image's task ID aligned with its own detection targets."""
    images, labels, tids = zip(*batch)
    for targets, tid in zip(labels, tids):
        if targets.numel() and (targets[:, 0] != tid).any():
            raise ValueError('Detection labels disagree with the image task ID')
    return torch.stack(images), list(labels), torch.tensor(tids, dtype=torch.long)


def seed_worker(worker_id):
    random.seed(torch.initial_seed() % 2**32)


def make_loader(split, batch_size=8, workers=4, img_size=640, smoke=False, seed=42, prepared=PATHS['prepared']):
    dataset = TaskAwareCOCODataset(Path(prepared) / f'{split}.json', img_size, split == 'train', smoke)
    if split == 'train':
        sampler = MixedTaskBatchSampler(dataset.task_to_indices, dataset.positive_indices, batch_size, seed=seed)
        collate = collate_mixed_fn
    else:
        sampler = TaskGroupedBatchSampler(dataset.task_to_indices, batch_size, shuffle=False, seed=seed)
        collate = collate_fn
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_sampler=sampler, num_workers=workers, collate_fn=collate,
                      worker_init_fn=seed_worker, generator=generator, pin_memory=torch.cuda.is_available(),
                      persistent_workers=workers > 0)


def build_dataloaders(batch_size=8, num_workers=4, img_size=640, smoke=False, seed=42):
    return tuple(make_loader(split, batch_size, num_workers, img_size, smoke, seed) for split in ('train', 'val'))
