"""Shared 14-task YOLO factory and checkpoint contract."""
from copy import deepcopy
from types import SimpleNamespace
from torch import nn
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from configs.task_config import MODEL_CONFIG, TASK_NAMES, FILM_CONFIG, DATASET_VERSION, PREPROCESSING
from utils.task_embeddings import validate_embeddings


CONDITIONAL_ARCHITECTURE = 'conditional_preferred_v1'
LEGACY_ARCHITECTURE = 'task_multiclass_v3'


class PreferredObjectLogit(nn.Module):
    """Retain the strongest pretrained object logit without changing its scale."""

    def forward(self, logits):
        return logits.amax(dim=1, keepdim=True)


def build_task_model(device='cpu', pretrained=True, model_yaml=None, architecture=None):
    yolo = YOLO(MODEL_CONFIG['base_model'] if pretrained else 'yolov8n.yaml')
    source = yolo.model
    config = deepcopy(model_yaml or source.yaml)
    # Format-3 checkpoints have nc=14 and no architecture marker.
    architecture = architecture or config.get('task_architecture') or (
        LEGACY_ARCHITECTURE if model_yaml is not None and config.get('nc') == len(TASK_NAMES)
        else CONDITIONAL_ARCHITECTURE)
    if architecture not in (CONDITIONAL_ARCHITECTURE, LEGACY_ARCHITECTURE):
        raise ValueError(f'Unknown task model architecture: {architecture}')
    conditional = architecture == CONDITIONAL_ARCHITECTURE
    model = DetectionModel(config, nc=80 if conditional else len(TASK_NAMES), verbose=False)
    if pretrained:
        model.load(source)
    if conditional:
        # Ultralytics 8.4 changed SPPF.cv1 to Identity; the supplied pretrained
        # YOLOv8n uses SiLU. These parameter-free semantics are absent from a
        # state_dict, so transfer alone silently changes the pretrained function.
        activation = config.get('sppf_cv1_activation', 'silu')
        if pretrained:
            source_activation = source.model[9].cv1.act
            if not isinstance(source_activation, (nn.SiLU, nn.Identity)):
                raise ValueError('Unsupported pretrained SPPF activation')
            activation = 'silu' if isinstance(source_activation, nn.SiLU) else 'identity'
        if activation not in ('silu', 'identity'):
            raise ValueError('Unsupported checkpoint SPPF activation')
        model.model[9].cv1.act = nn.SiLU(inplace=True) if activation == 'silu' else nn.Identity()
        model.yaml['sppf_cv1_activation'] = activation
        head = model.model[-1]
        if len(head.cv3) != 3 or head.nc != 80 or getattr(head, 'end2end', False):
            raise ValueError('Conditional model requires the standard 80-class YOLOv8n Detect head')
        for branch in head.cv3:
            # Appending preserves every pretrained convolution and state-dict key.
            # FiLM-only training therefore starts from learned object confidence,
            # instead of a frozen randomly initialized task classifier.
            branch.add_module('preferred_object', PreferredObjectLogit())
        head.nc = 1
        head.no = head.reg_max * 4 + head.nc
        model.yaml['nc'] = 1
        model.yaml['task_architecture'] = architecture
        model.names = {0: 'preferred object for the requested task'}
    else:
        model.names = dict(enumerate(TASK_NAMES))
    model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    yolo.model = model.to(device)
    yolo.model_architecture = architecture
    return yolo


def checkpoint_metadata(yolo, embeddings):
    architecture = getattr(yolo, 'model_architecture', LEGACY_ARCHITECTURE)
    conditional = architecture == CONDITIONAL_ARCHITECTURE
    return {'format_version': 4 if conditional else 3,
            'architecture': architecture, 'detection_classes': 1 if conditional else len(TASK_NAMES),
            'task_names': TASK_NAMES, 'model_yaml': deepcopy(yolo.model.yaml),
            'film_config': deepcopy(FILM_CONFIG), 'task_embeddings': embeddings.detach().cpu(),
            'supported_tasks': getattr(yolo, 'supported_tasks', []), 'preprocessing': PREPROCESSING,
            'dataset_version': DATASET_VERSION, 'dataset_id': getattr(yolo, 'dataset_id', None),
            'label_semantics': 'human_preferred_objects', 'task_id_convention': 'zero_based_reference_order'}


def validate_checkpoint(ck):
    if (ck.get('format_version') not in (3, 4) or ck.get('task_names') != TASK_NAMES
            or ck.get('dataset_version') != DATASET_VERSION or ck.get('preprocessing') != PREPROCESSING
            or ck.get('film_config') != FILM_CONFIG):
        raise ValueError('Incompatible checkpoint. Train fresh on the official 14-task annotations; old ten-task weights cannot be resumed.')
    if ck['format_version'] == 4 and (
            ck.get('architecture') != CONDITIONAL_ARCHITECTURE
            or ck.get('detection_classes') != 1
            or ck.get('model_yaml', {}).get('task_architecture') != CONDITIONAL_ARCHITECTURE
            or ck.get('model_yaml', {}).get('sppf_cv1_activation') not in ('silu', 'identity')):
        raise ValueError('Invalid conditional preferred-object checkpoint architecture')
    validate_embeddings(ck['task_embeddings'])
