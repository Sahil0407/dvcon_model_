"""Training batch regression tests: every pair once and per-image conditioning."""
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch

from configs.task_config import DATASET_VERSION, ROOT, TASK_NAMES
from utils.task_dataset import MixedTaskBatchSampler, collate_mixed_fn, make_loader


class DatasetContractTests(unittest.TestCase):
    def test_every_pair_once_and_epoch_determinism(self):
        tasks = {0: list(range(17)), 4: list(range(17, 29)), 13: list(range(29, 41))}
        sampler = MixedTaskBatchSampler(tasks, list(range(0, 41, 2)), 8, seed=19)
        first = list(sampler)
        self.assertEqual(first, list(sampler))
        self.assertEqual(first, list(MixedTaskBatchSampler(tasks, list(range(0, 41, 2)), 8, seed=19)))
        self.assertEqual(sorted(index for batch in first for index in batch), list(range(41)))
        self.assertEqual([len(batch) for batch in first], [8, 8, 8, 8, 8, 1])
        self.assertEqual(len(first), len(sampler))
        self.assertTrue(any(any(i < 17 for i in batch) and any(i >= 17 for i in batch) for batch in first))
        sampler.set_epoch(1)
        self.assertNotEqual(first, list(sampler))
        sampler.set_epoch(0)
        self.assertEqual(first, list(sampler))

    def test_positive_coverage_including_remainder_and_scarce_cases(self):
        for size in (0, 1, 2, 7, 8, 9, 17, 41):
            for batch_size in (1, 2, 8, 64):
                for positive_count in sorted({0, min(1, size), size // 2, size}):
                    for seed in (1, 17):
                        with self.subTest(size=size, batch_size=batch_size, positive_count=positive_count, seed=seed):
                            positives = set(range(positive_count))
                            sampler = MixedTaskBatchSampler({0: list(range(size))}, sorted(positives), batch_size, seed=seed)
                            batches = list(sampler)
                            self.assertEqual(sorted(index for batch in batches for index in batch), list(range(size)))
                            self.assertEqual(sum(bool(positives.intersection(batch)) for batch in batches), min(positive_count, len(batches)))
                            self.assertTrue(all(0 < len(batch) <= batch_size for batch in batches))

    def test_collation_preserves_per_image_task_and_boxes(self):
        batch = [
            (torch.full((3, 4, 4), 0.1), torch.tensor([[9., .2, .3, .1, .2]]), 9),
            (torch.full((3, 4, 4), 0.2), torch.empty(0, 5), 2),
            (torch.full((3, 4, 4), 0.3), torch.tensor([[13., .6, .7, .2, .1]]), 13),
        ]
        images, labels, task_ids = collate_mixed_fn(batch)
        self.assertEqual(task_ids.dtype, torch.long)
        self.assertEqual(task_ids.tolist(), [9, 2, 13])
        embeddings = torch.arange(len(TASK_NAMES) * 384).reshape(len(TASK_NAMES), 384)
        conditioned = embeddings[task_ids]
        for index, (expected_image, expected_labels, expected_tid) in enumerate(batch):
            self.assertTrue(torch.equal(images[index], expected_image))
            self.assertTrue(torch.equal(labels[index], expected_labels))
            self.assertTrue(torch.equal(conditioned[index], embeddings[expected_tid]))
            if labels[index].numel():
                self.assertTrue((labels[index][:, 0] == task_ids[index]).all())
        with self.assertRaisesRegex(ValueError, 'disagree'):
            collate_mixed_fn([(batch[0][0], batch[0][1], 2)])

    def test_loaders_use_mixed_train_and_legacy_grouped_validation(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            root = Path(folder)
            image = root / 'fixture.png'
            Image.new('RGB', (8, 8), 'white').save(image)
            samples = [{'image': str(image), 'image_id': index, 'task_id': tid,
                        'width': 8, 'height': 8, 'labels': [[tid, .5, .5, .5, .5]] if index < 2 else []}
                       for index, tid in enumerate([0, 1, 2, 0, 1])]
            for split in ('train', 'val'):
                (root / f'{split}.json').write_text(json.dumps({
                    'dataset_version': DATASET_VERSION, 'dataset_id': 'fixture',
                    'task_names': TASK_NAMES, 'split': split, 'samples': samples}))
            train = make_loader('train', batch_size=3, workers=0, img_size=8, prepared=root)
            self.assertIsInstance(train.batch_sampler, MixedTaskBatchSampler)
            actual = []
            for images, labels, tids in train:
                self.assertEqual(len(images), len(tids))
                self.assertEqual(tids.dtype, torch.long)
                self.assertTrue(any(targets.numel() for targets in labels))
                actual.extend(tids.tolist())
                for targets, tid in zip(labels, tids):
                    self.assertTrue((targets[:, 0] == tid).all())
            self.assertEqual(sorted(actual), [0, 0, 1, 1, 2])
            val = make_loader('val', batch_size=3, workers=0, img_size=8, prepared=root)
            for _, labels, tid in val:
                self.assertIsInstance(tid, int)
                self.assertTrue(all((targets[:, 0] == tid).all() for targets in labels))


if __name__ == '__main__':
    unittest.main()
