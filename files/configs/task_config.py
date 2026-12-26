"""COCO-Tasks reference order. CLI IDs are zero-based; source IDs are ID + 1."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK_NAMES = [
    'step on something', 'sit comfortably', 'place flowers',
    'get potatoes out of fire', 'water plant', 'get lemon out of tea',
    'dig hole', 'open bottle of beer', 'open parcel', 'serve wine',
    'pour sugar', 'smear butter', 'extinguish fire', 'pound carpet',
]
DATASET_VERSION = 'coco_tasks_cvpr2019_preferred_v1'
ANNOTATION_COMMIT = '00d48feea999f109901fa74e5d4554f2fce9455a'
PREPROCESSING = 'rgb_stretch_0_1'
MODEL_CONFIG = {
    'base_model': str(ROOT / 'yolov8n.pt'),
    'num_tasks': 14, 'num_classes': 1, 'img_size': 640,
    'batch_size': 8, 'epochs': 100, 'device': 'cuda', 'workers': 4,
    'patience': 20, 'save_period': 10, 'seed': 42,
    'early_stopping': True, 'accumulate': 4, 'recipe_version': 3,
}
FILM_CONFIG = {
    'text_encoder': 'all-MiniLM-L6-v2', 'embed_dim': 384,
    'injection_layers': {'model.model.15': 64, 'model.model.18': 128, 'model.model.21': 256},
    'film_hidden_dims': {15: 64, 18: 128, 21: 128}, 'dropout': 0.1,
}
PATHS = {
    'annotations': str(ROOT / 'data/coco_tasks/annotations'),
    'image_root': str(ROOT / 'data/coco/images'),
    'prepared': str(ROOT / 'data/coco_tasks_prepared'),
    'task_embeddings': str(ROOT / 'data/task_embeddings_14.pt'),
    'output': str(ROOT / 'runs'),
}
