"""Regression tests for the official 14-task training contract."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from ultralytics.utils.loss import v8DetectionLoss

from configs.task_config import TASK_NAMES, ROOT, DATASET_VERSION
from models.task_model import build_task_model, checkpoint_metadata, validate_checkpoint
from models.film_injection import FiLMLayer, FiLMHookManager
from prepare_dataset import annotation_samples, is_validation
from utils.task_dataset import TaskAwareCOCODataset, TaskGroupedBatchSampler, collate_fn
from utils.task_embeddings import load_task_embeddings
from utils.evaluation import loss_batch, evaluate_loader
from train import configure_phase, atomic_save
from utils.training_policy import build_optimizer, new_selection_state, update_selection, should_stop, phase_rates


class PipelineTests(unittest.TestCase):
    def test_reference_order(self):
        self.assertEqual(len(TASK_NAMES), 14)
        self.assertEqual(TASK_NAMES[4], 'water plant')
        self.assertEqual(TASK_NAMES[9], 'serve wine')
        self.assertEqual(TASK_NAMES[13], 'pound carpet')

    def test_preferred_instances_not_category_rules(self):
        data = {'images': [{'id': 1, 'width': 100, 'height': 50, 'file_name': 'a.jpg'},
                           {'id': 2, 'width': 100, 'height': 50, 'file_name': 'b.jpg'}],
                'annotations': [
                    {'id': 1, 'image_id': 1, 'category_id': 1, 'COCO_category_id': 47, 'bbox': [10, 5, 20, 10]},
                    {'id': 2, 'image_id': 1, 'category_id': 0, 'COCO_category_id': 47, 'bbox': [50, 5, 20, 10]},
                    {'id': 3, 'image_id': 2, 'category_id': 0, 'COCO_category_id': 46, 'bbox': [10, 5, 20, 10]},
                    {'id': 4, 'image_id': 2, 'category_id': 0, 'COCO_category_id': 46, 'bbox': [10, 5, 20, 0]}]}
        rows = annotation_samples(data, 9)
        self.assertEqual(rows[0]['labels'], [[9, 0.2, 0.2, 0.2, 0.2]])
        self.assertEqual(len(rows[0]['nonpreferred_boxes']), 1)
        self.assertEqual(rows[1]['labels'], [])
        self.assertEqual(rows[1]['ignored_degenerate_nonpreferred'], 1)

    def test_split_assignment_is_image_global(self):
        # Task identity never enters the split decision.
        assigned = {i: is_validation(i) for i in range(1000)}
        self.assertTrue(50 < sum(assigned.values()) < 150)
        self.assertEqual(assigned, {i: is_validation(i) for i in reversed(range(1000))})

    def test_flip_boxes_and_pixels(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            root = Path(folder)
            im = root / 'image.jpg'
            Image.new('RGB', (100, 50), 'white').save(im)
            manifest = root / 'train.json'
            manifest.write_text(json.dumps({'dataset_version': DATASET_VERSION, 'dataset_id': 'fixture',
                'task_names': TASK_NAMES, 'split': 'train', 'samples': [
                    {'image': str(im), 'image_id': 1, 'task_id': 13, 'width': 100, 'height': 50,
                     'labels': [[13, 0.2, 0.5, 0.1, 0.2]]}]}))
            ds = TaskAwareCOCODataset(manifest, 64, True)
            with patch('utils.task_dataset.random.random', return_value=0):
                image, labels, tid = ds[0]
            self.assertAlmostEqual(labels[0, 1].item(), 0.8)
            self.assertTrue(0 <= image.min() <= image.max() <= 1)
            self.assertEqual(tid, 13)

    def test_sampler_determinism_and_batch_tasks(self):
        sampler = TaskGroupedBatchSampler({1: list(range(8)), 9: list(range(8, 15))}, 2, True)
        self.assertEqual(len(list(sampler)), 7)
        self.assertEqual(list(sampler), list(sampler))
        first = list(sampler)
        sampler.set_epoch(1)
        self.assertNotEqual(first, list(sampler))
        for batch in sampler:
            self.assertTrue(all(i < 8 for i in batch) or all(i >= 8 for i in batch))
        with self.assertRaises(ValueError):
            collate_fn([(torch.zeros(3, 4, 4), torch.zeros(0, 5), 0),
                        (torch.zeros(3, 4, 4), torch.zeros(0, 5), 1)])

    def test_film_identity_and_duplicate_hooks(self):
        layer = FiLMLayer()
        x = torch.randn(2, 64, 8, 8)
        self.assertTrue(torch.equal(x, layer(x, torch.randn(2, 384))))

    def test_geometry_and_task_filter(self):
        from inference import restore_boxes
        from ultralytics.utils.nms import non_max_suppression
        boxes = torch.tensor([[64., 128., 320., 512.]])
        self.assertTrue(torch.equal(restore_boxes(boxes, 640, (480, 1280, 3)), torch.tensor([[128., 96., 640., 384.]])))
        pred = torch.zeros(1, 4 + len(TASK_NAMES), 2)
        pred[0, :4, :] = torch.tensor([[20., 45.], [20., 45.], [10., 10.], [10., 10.]])
        pred[0, 4 + 9, 0] = 0.9
        pred[0, 4 + 4, 1] = 0.95
        det = non_max_suppression(pred, classes=[9], nc=len(TASK_NAMES))[0]
        self.assertEqual(len(det), 1)
        self.assertEqual(det[0, 5].item(), 9)

    def test_reject_legacy_checkpoint_and_embedding_order(self):
        with self.assertRaises(ValueError):
            validate_checkpoint({'format_version': 2})
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            path = Path(folder) / 'emb.pt'
            torch.save({'task_names': list(reversed(TASK_NAMES)), 'embeddings': torch.rand(14, 384)}, path)
            with self.assertRaises(ValueError):
                load_task_embeddings(path)

    def test_requested_task_is_not_discarded_by_other_class(self):
        from utils.postprocess import task_nms
        pred = torch.zeros(1, 18, 1)
        pred[0, :4, 0] = torch.tensor([20., 20., 10., 10.])
        pred[0, 4 + 1, 0] = 0.6
        pred[0, 4 + 2, 0] = 0.9
        original = pred.clone()
        det = task_nms(pred, 1, 0.25)[0]
        self.assertEqual(len(det), 1)
        self.assertAlmostEqual(det[0, 4].item(), 0.6)
        self.assertEqual(det[0, 5].item(), 1)
        self.assertTrue(torch.equal(pred, original))

    def test_selection_and_full_finetuning_guarantee(self):
        state = new_selection_state()
        settings = {'early_stopping': False, 'patience': 20}
        for epoch in range(1, 101):
            phase, rates = phase_rates(epoch, 100)
            loss, best, full = update_selection(state, {'map': 0.3 if epoch == 2 else 0.2, 'val_loss': 1/epoch,
                'confidence_sweep': {'0.5': {'f1': 0.7 if epoch == 8 else 0.4}}}, epoch, phase)
            self.assertFalse(should_stop(state, settings))
            if epoch == 51:
                self.assertEqual(phase, 3)
                self.assertTrue(all(v > 0 for v in rates.values()))
                self.assertEqual(state['full_epochs_completed'], 1)
            if epoch <= 70:
                self.assertFalse(should_stop(state, {'early_stopping': True, 'patience': 20}))
            if epoch == 71:
                self.assertTrue(should_stop(state, {'early_stopping': True, 'patience': 20}))
        self.assertEqual(state['full_epochs_completed'], 50)
        self.assertEqual(state['best_map_epoch'], 2)
        self.assertEqual(state['best_loss_epoch'], 100)
        self.assertEqual(state['best_full_epoch'], 51)
        self.assertEqual(state['best_confidence_epoch'], 8)
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            path = Path(folder) / 'state.pt'
            atomic_save({'selection_state': state}, path)
            restored = torch.load(path, weights_only=True)['selection_state']
            self.assertEqual(restored, state)

    def test_precision_recall_counts_duplicates_and_empty_ground_truth(self):
        from utils.evaluation import detection_counts
        gt = torch.tensor([[0., 0., 10., 10.]])
        det = torch.tensor([[0., 0., 10., 10., .9, 1.], [0., 0., 10., 10., .8, 1.]])
        self.assertEqual(detection_counts(det, gt, .5), (1, 1, 0))
        self.assertEqual(detection_counts(det, gt, .95), (0, 0, 1))
        self.assertEqual(detection_counts(det, torch.zeros(0, 4), .5), (0, 2, 0))

    def test_train_validate_checkpoint_inference(self):
        from inference import run_inference
        model = build_task_model('cpu', pretrained=False)
        self.assertEqual(model.model.model[-1].nc, 1)
        film = FiLMHookManager(model).to('cpu')
        film.register_hooks()
        with self.assertRaises(RuntimeError):
            film.register_hooks()
        embeddings = torch.randn(14, 384)
        optimizer = build_optimizer(model, film)
        configure_phase(model, optimizer, 1)
        self.assertFalse(model.model.model[0].training)
        before = model.model.model[-1].cv3[0][2].weight.detach().clone()
        criterion = v8DetectionLoss(model.model)
        images = torch.rand(2, 3, 64, 64)
        labels = [torch.tensor([[13., 0.5, 0.5, 0.4, 0.4]]), torch.zeros(0, 5)]
        film.set_task_embedding(embeddings[13:14].expand(2, -1))
        loss, _ = criterion(model.model(images), loss_batch(labels, 'cpu', conditional=True))
        self.assertTrue(torch.isfinite(loss).all())
        loss.sum().backward()
        self.assertGreater(film.film_layers['layer_15'].gamma_net[-1].weight.grad.abs().sum().item(), 0)
        optimizer.step()
        self.assertTrue(torch.equal(before, model.model.model[-1].cv3[0][2].weight))
        configure_phase(model, optimizer, 21)
        self.assertTrue(next(model.model.model[15].parameters()).requires_grad)
        self.assertFalse(next(model.model.model[0].parameters()).requires_grad)
        configure_phase(model, optimizer, 51)
        self.assertTrue(next(model.model.model[0].parameters()).requires_grad)
        backbone_before = next(model.model.model[0].parameters()).detach().clone()
        optimizer.zero_grad(set_to_none=True)
        full_loss, _ = criterion(model.model(images), loss_batch(labels, 'cpu', conditional=True))
        full_loss.sum().backward()
        optimizer.step()
        self.assertFalse(torch.equal(backbone_before, next(model.model.model[0].parameters())))
        metrics = evaluate_loader(model, film, embeddings, [(images, labels, 13)], torch.device('cpu'), criterion)
        self.assertEqual(metrics['tasks'][13]['negative_images'], 1)
        self.assertEqual(metrics['tasks'][13]['positive_images'], 1)
        model.supported_tasks = list(range(14))
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            ck = Path(folder) / 'model.pt'
            atomic_save({**checkpoint_metadata(model, embeddings), 'yolo_state': model.model.state_dict(),
                         'film_state': film.state_dict()}, ck)
            validate_checkpoint(torch.load(ck, weights_only=False))
            image = Path(folder) / 'image.jpg'
            Image.new('RGB', (100, 50), 'white').save(image)
            run_inference(str(image), str(ck), task_ids=[13], img_size=64, save_dir=folder, top_k=1)
            saved = json.loads((Path(folder) / 'image_task_13.json').read_text())
            self.assertEqual(saved[0]['reference_task_id'], 14)
            self.assertLessEqual(len(saved[0]['detections']), 1)
        film.remove_hooks()


if __name__ == '__main__':
    unittest.main()
