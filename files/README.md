# Run inference with your own image

Extract the entire ZIP and open a terminal in files/ (the folder containing inference.py).
Use a Python environment with pip. Run these commands, replacing the image path with your own.

    python -m pip install -r requirements.txt
    python inference.py --image "your_image.jpg" --checkpoint best.pt --task_id 3

Task 3 means "get potatoes out of fire". Choose a task from the table below or replace --task_id 3 with --all_tasks.
Look in inference_out/ for the annotated image and JSON. A task may return no detections.
Use --img-size 256 to override the default input size.

best.pt is the trained software detector and contains its own learned FiLM parameters and task embeddings.
The standalone data/task_embeddings_14.pt and pretrained yolov8n.pt are included for reuse.
No dataset or FPGA is required for inference. The training notes below assume separate training data.

﻿# DVCon: task-conditioned preferred-object detection

Train a fresh model with `python train.py`. This entry point follows the reference script's initialize / load / train / save organization; implementation lives in `train_engine.py`.

## Preserved training phases

| Epochs | Parameters updated |
|---|---|
| 1-20 | FiLM only; entire pretrained detector frozen |
| 21-50 | FiLM + neck (layers 10-21); backbone and detection head frozen |
| 51-100 | FiLM + backbone + neck + detection head |

FiLM hooks remain at **15 / 18 / 21**, with **64 / 128 / 256** channels. The fixed DFL projection never trains. BatchNorm running statistics remain fixed throughout; affine parameters follow their phase. This avoids changing the function of frozen layers and avoids a training/inference normalization mismatch with small batches.

Early stopping monitors validation mAP50:95 only in the full phase, with patience 20 and at least 20 full epochs. With an improvement at epoch 51 and none afterward, stopping occurs at epoch 71. Use `--no-early-stopping` to finish all requested epochs. Production runs require at least 70 epochs so every phase can execute.

## What the model predicts

There are **14 task inputs and one conditional detection class**: preferred object for the supplied task. The pretrained YOLOv8n classifier's 80 logits are reduced by a maximum at each anchor, retaining all pretrained convolutional features and box regression. With identity FiLM, the initial confidence is exactly the maximum ordinary pretrained category confidence. Training then learns task-conditioned preference from the official annotations; there is no hand-written task-to-category mapping and no confidence boost.

This matters for the FiLM-only phase: it conditions an existing detector instead of trying to use a newly randomized frozen task head. Task names resolve to stored 384-dimensional MiniLM embeddings; the language encoder is not run for each image. Each image receives its own task embedding. All three detector scales execute; this implementation does not skip layers or claim sparse FPGA acceleration.

The 80 internal category channels are initialization features, not supervised category identities after fine-tuning. Outputs identify the selected object by its bounding box and requested task. They do not promise a reliable COCO category name or arbitrary open-ended language understanding.

## Task order (unchanged)

| CLI ID | Reference ID | Task |
|---|---|---|
| 0 | 1 | step on something |
| 1 | 2 | sit comfortably |
| 2 | 3 | place flowers |
| 3 | 4 | get potatoes out of fire |
| 4 | 5 | water plant |
| 5 | 6 | get lemon out of tea |
| 6 | 7 | dig hole |
| 7 | 8 | open bottle of beer |
| 8 | 9 | open parcel |
| 9 | 10 | serve wine |
| 10 | 11 | pour sugar |
| 11 | 12 | smear butter |
| 12 | 13 | extinguish fire |
| 13 | 14 | pound carpet |

## Data and evaluation

The [authors' annotations](https://github.com/coco-tasks/dataset), pinned to commit `00d48feea999f109901fa74e5d4554f2fce9455a`, supervise preferred instances (`category_id=1`). `COCO_category_id` is not a task selection rule. Nonpreferred objects and empty task/image pairs remain background. Data inspection checked 63,000 pairs, 28 source hashes, and 39,809 unique image file structures/dimensions; see `runs/diagnostics/ps_data_audit.json`.

| Split | Task/image pairs | Unique images |
|---|---:|---:|
| Train | 45,430 | 27,294 |
| Validation | 4,970 | 3,010 |
| Official test | 12,600 | 9,505 |

Splits are disjoint by image ID across every task. Training now mixes tasks and distributes positive pairs across batches, visits every pair once per epoch, and retains every negative pair. Validation/test keep the original distribution. RGB square resizing, normalization to [0,1], horizontal box-aware flipping and color jitter remain unchanged.

The existing annotations, manifests and embeddings can be reused. On a new machine with the COCO images available:

```powershell
python -m pip install -r requirements.txt
python download_coco_tasks.py
python prepare_dataset.py
python -m utils.task_embeddings
python train.py
```

Defaults: 100 epochs, 640 pixels, batch 8, four workers, gradient accumulation 4, CUDA when available. To reduce memory use: `python train.py --batch-size 4 --workers 2`. Loss and accumulated gradients are averaged by the actual image count. Nonfinite losses/gradients stop training.

## Checkpoints and readable progress

New runs use `runs/run_YYYYMMDD_HHMMSS` (smoke tests use `runs/smoke_*`). Each epoch saves `last.pt`, `metrics.jsonl`, `metrics.csv`, and `task_metrics.csv`. The CSVs expose precision, recall, F1, task mAP and losses without navigating nested JSON. Selection checkpoints are:

- `best.pt`: best validation mAP50:95 over all epochs.
- `best_full.pt`: best validation mAP50:95 in the full phase.
- `best_loss.pt`: lowest validation loss, for diagnosis.
- `best_confidence.pt`: best validation F1 at confidence 0.5.
- `checkpoints/epoch_NNNN.pt`: every ten epochs.

Checkpoints include architecture, task embeddings/order, optimizer, selection state and RNG state. Format-3 fourteen-logit checkpoints remain loadable for inference; they cannot resume the new format-4 training recipe. **Start fresh for this repair.** Existing runs and prediction artifacts are retained.

```powershell
python train.py --resume runs/run_YYYYMMDD_HHMMSS/last.pt
```

Resume with the original epochs, image/batch size, accumulation, seed and early-stopping settings. Ctrl+C saves after the current training update (or after validation if it is in progress). An interrupted epoch restarts from its beginning; exact batch replay is not promised.

## Most appropriate object

```powershell
python inference.py --image IMAGE.jpg --checkpoint runs/run_YYYYMMDD_HHMMSS/best.pt --task "sit comfortably"
python inference.py --image IMAGE.jpg --checkpoint runs/run_YYYYMMDD_HHMMSS/best.pt --task "serve wine" --top-k 0
python inference.py --image IMAGE.jpg --checkpoint runs/run_YYYYMMDD_HHMMSS/best.pt --all_tasks
```

Default output is the highest-confidence surviving candidate for the task; `--top-k 0` shows all candidates for diagnosis. Empty output is permitted. JSON contains the best box, original-image coordinates, score, reference task ID and checkpoint identity. Scores are detection confidence, not calibrated success probabilities. Smoke checkpoint use prints a warning and is recorded in JSON. The 14-pass `--all_tasks` mode and host forward/NMS timing are not single-task FPGA latency measurements.

```powershell
python evaluate.py --checkpoint runs/run_YYYYMMDD_HHMMSS/best.pt --split val
python evaluate.py --checkpoint runs/run_YYYYMMDD_HHMMSS/best.pt --split test
```

Select the checkpoint on validation, then use the official test once for final evaluation. Metrics include mAP50:95, per-task precision/recall/F1 sweeps, top-1 success at IoU 0.5, and abstention on negative pairs. Pretrained COCO2017 imagery can overlap COCO-Tasks2014 test imagery, so this is not a strict reproduction of the paper's detector-pretraining protocol.

## Verification and contest boundary

```powershell
python -m unittest test_inference test_model_contract test_dataset_contract -v
python smoke_verify.py
python overfit_check.py
```

Smoke tests verify execution; tiny-set overfitting tests learnability. Neither establishes unseen-image accuracy. The next full run must improve held-out per-task recall and selection quality; a code repair cannot guarantee an accuracy target.

