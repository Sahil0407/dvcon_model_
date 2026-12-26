"""Generate named embeddings for the 14 reference tasks: python -m utils.task_embeddings."""
from pathlib import Path
import torch
from configs.task_config import TASK_NAMES, FILM_CONFIG, PATHS


def generate_task_embeddings(save_path=PATHS['task_embeddings'], verbose=True):
    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(FILM_CONFIG['text_encoder'])
    embeddings = encoder.encode(TASK_NAMES, convert_to_tensor=True, normalize_embeddings=True,
                                show_progress_bar=verbose).float().cpu()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({'task_names': TASK_NAMES, 'encoder': FILM_CONFIG['text_encoder'], 'embeddings': embeddings}, save_path)
    print(f'Saved {tuple(embeddings.shape)} embeddings to {save_path}')
    return embeddings


def validate_embeddings(embeddings):
    if embeddings.shape != (len(TASK_NAMES), FILM_CONFIG['embed_dim']) or not torch.isfinite(embeddings).all():
        raise ValueError('Invalid 14-task embedding matrix')
    return embeddings.float()


def load_task_embeddings(path=PATHS['task_embeddings'], device='cpu'):
    payload = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or payload.get('task_names') != TASK_NAMES or payload.get('encoder') != FILM_CONFIG['text_encoder']:
        raise ValueError('Old/mismatched embeddings; run python -m utils.task_embeddings')
    return validate_embeddings(payload['embeddings'])


if __name__ == '__main__':
    generate_task_embeddings()
