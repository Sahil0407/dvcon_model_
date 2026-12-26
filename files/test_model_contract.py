"""Verify real pretrained predictions, phase freezing, and checkpoint compatibility."""
import unittest

import torch
from ultralytics import YOLO
from ultralytics.utils.loss import v8DetectionLoss

from configs.task_config import MODEL_CONFIG
from models.film_injection import FiLMHookManager
from models.task_model import (build_task_model, checkpoint_metadata, validate_checkpoint,
                               CONDITIONAL_ARCHITECTURE, LEGACY_ARCHITECTURE)
from utils.training_policy import (build_optimizer, configure_phase, phase_rates,
                                   new_selection_state, update_selection, should_stop)


class ConditionalModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_pretrained_weights_boxes_and_object_scores_are_preserved(self):
        source = YOLO(MODEL_CONFIG['base_model']).model.eval()
        yolo = build_task_model(pretrained=True)
        yolo.model.eval()
        self.assertEqual(set(source.state_dict()), set(yolo.model.state_dict()))
        for name, value in source.state_dict().items():
            self.assertTrue(torch.equal(value, yolo.model.state_dict()[name]), name)
        images = torch.rand(2, 3, 64, 64)
        with torch.inference_mode():
            original = source(images)[0]
            conditional = yolo.model(images)[0]
        self.assertEqual(conditional.shape[1], 5)
        torch.testing.assert_close(conditional[:, :4], original[:, :4], rtol=0, atol=0)
        torch.testing.assert_close(conditional[:, 4], original[:, 4:].amax(1), rtol=1e-6, atol=1e-7)

    def test_exact_freeze_boundaries_and_real_gradient_updates(self):
        yolo = build_task_model(pretrained=True)
        film = FiLMHookManager(yolo)
        film.register_hooks()
        optimizer = build_optimizer(yolo, film)
        criterion = v8DetectionLoss(yolo.model)
        images = torch.rand(2, 3, 64, 64)
        film.set_task_embedding(torch.randn(2, 384))
        targets = {'batch_idx': torch.tensor([0, 1]), 'cls': torch.zeros(2, 1),
                   'bboxes': torch.tensor([[.5, .5, .4, .4], [.4, .4, .3, .3]])}
        try:
            for epoch, phase in ((1, 1), (20, 1), (21, 2), (50, 2), (51, 3)):
                self.assertEqual(configure_phase(yolo, optimizer, epoch), phase)
                for index, layer in enumerate(yolo.model.model):
                    expected = phase == 3 or (phase == 2 and 10 <= index <= 21)
                    for name, parameter in layer.named_parameters():
                        self.assertEqual(parameter.requires_grad,
                                         expected and 'dfl.conv.weight' not in name,
                                         f'epoch={epoch}, layer={index}, parameter={name}')
                norms = [m for m in yolo.model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
                self.assertTrue(all(not m.training for m in norms))
                if epoch not in (1, 21, 51):
                    continue
                bn_before = [(m.running_mean.clone(), m.running_var.clone()) for m in norms]
                model_before = {name: p.detach().clone() for name, p in yolo.model.named_parameters()}
                optimizer.zero_grad(set_to_none=True)
                loss, _ = criterion(yolo.model(images), targets)
                self.assertTrue(torch.isfinite(loss).all())
                loss.sum().backward()
                self.assertGreater(film.film_layers['layer_15'].gamma_net[-1].weight.grad.abs().sum(), 0)
                if phase == 1:
                    self.assertTrue(all(p.grad is None for p in yolo.model.parameters()))
                optimizer.step()
                for module, (mean, variance) in zip(norms, bn_before):
                    self.assertTrue(torch.equal(module.running_mean, mean))
                    self.assertTrue(torch.equal(module.running_var, variance))
                changed_stages = set()
                for name, parameter in yolo.model.named_parameters():
                    if not torch.equal(model_before[name], parameter):
                        index = int(name.split('.')[1])
                        changed_stages.add('backbone' if index < 10 else 'neck' if index <= 21 else 'head')
                self.assertEqual(changed_stages, set() if phase == 1 else {'neck'} if phase == 2
                                 else {'neck', 'backbone', 'head'})
        finally:
            film.remove_hooks()

    def test_new_and_legacy_checkpoint_reconstruction(self):
        for architecture, version, classes in ((CONDITIONAL_ARCHITECTURE, 4, 1),
                                                (LEGACY_ARCHITECTURE, 3, 14)):
            original = build_task_model(pretrained=False, architecture=architecture)
            metadata = checkpoint_metadata(original, torch.randn(14, 384))
            self.assertEqual(metadata['format_version'], version)
            validate_checkpoint(metadata)
            # Inference reconstructs directly from YAML, including old nc=14 files.
            restored = build_task_model(pretrained=False, model_yaml=metadata['model_yaml'])
            restored.model.load_state_dict(original.model.state_dict(), strict=True)
            self.assertEqual(restored.model.model[-1].nc, classes)
            self.assertEqual(restored.model_architecture, architecture)
            original.model.eval()
            restored.model.eval()
            images = torch.rand(1, 3, 64, 64)
            with torch.inference_mode():
                torch.testing.assert_close(original.model(images)[0], restored.model(images)[0],
                                           rtol=0, atol=0)

    def test_mixed_task_loss_nms_and_evaluation_keep_image_identity(self):
        from utils.evaluation import loss_batch, evaluate_loader
        from utils.postprocess import task_nms
        ids = torch.tensor([3, 13])
        labels = [torch.tensor([[3., .5, .5, .4, .4]]), torch.empty(0, 5)]
        targets = loss_batch(labels, 'cpu', conditional=True)
        self.assertEqual(targets['cls'].tolist(), [[0.]])
        self.assertEqual(targets['batch_idx'].tolist(), [0])
        self.assertEqual(labels[0][0, 0], 3)  # Ground truth task IDs stay intact.
        pred = torch.tensor([[[32.], [32.], [20.], [20.], [.8]],
                             [[32.], [32.], [20.], [20.], [.7]]])
        dets = task_nms(pred, ids, conf=.25)
        self.assertEqual([int(det[0, 5]) for det in dets], [3, 13])
        torch.testing.assert_close(torch.stack([det[0, 4] for det in dets]), pred[:, 4, 0])
        yolo = build_task_model(pretrained=False)
        film = FiLMHookManager(yolo)
        film.register_hooks()
        try:
            embeddings = torch.randn(14, 384)
            metrics = evaluate_loader(yolo, film, embeddings,
                                      [(torch.rand(2, 3, 64, 64), labels, ids)],
                                      torch.device('cpu'), v8DetectionLoss(yolo.model))
            self.assertEqual(metrics['tasks'][3]['positive_images'], 1)
            self.assertEqual(metrics['tasks'][13]['negative_images'], 1)
            self.assertEqual(metrics['images'], 2)
            torch.testing.assert_close(film._task_emb, embeddings[ids])
        finally:
            film.remove_hooks()

    def test_early_stop_cannot_skip_requested_training_stages(self):
        state = new_selection_state()
        settings = {'early_stopping': True, 'patience': 20}
        for epoch in range(1, 72):
            phase, rates = phase_rates(epoch)
            self.assertEqual(phase, 1 if epoch <= 20 else 2 if epoch <= 50 else 3)
            self.assertEqual(rates['head'] > 0, epoch >= 51)
            update_selection(state, {'map': .2, 'val_loss': 1.}, epoch, phase)
            self.assertEqual(should_stop(state, settings), epoch == 71)


if __name__ == '__main__':
    unittest.main()
