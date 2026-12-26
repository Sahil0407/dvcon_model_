"""Train DVCon's 14-task detector with the preserved three-phase FiLM schedule.

Epochs 1-20: FiLM only. 21-50: FiLM + neck. 51+: full fine-tuning.
FiLM hooks stay at layers 15, 18 and 21. Implementation: train_engine.py.
"""
import argparse

# Keep train()/checkpoint helper imports compatible with existing tools.
from train_engine import train, atomic_save, make_checkpoint
from utils.training_policy import configure_phase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--img-size', type=int)
    parser.add_argument('--device')
    parser.add_argument('--smoke', action='store_true', help='Tiny execution check; not an accuracy run')
    parser.add_argument('--early-stopping', action=argparse.BooleanOptionalAction, default=None,
                        help='Patience 20 in the full phase; never stops before that phase')
    parser.add_argument('--accumulate', type=int)
    args = parser.parse_args()

    # 1. Initialize the pretrained detector and task embeddings.
    # 2. Register the unchanged FiLM hooks at 15 / 18 / 21.
    # 3. Load official preferred-object data with per-image task conditioning.
    # 4. Train through the fixed 1-20 / 21-50 / 51+ segregation.
    # 5. Save resumable checkpoints, validation metrics and readable CSV files.
    train(resume_path=args.resume, epochs=args.epochs, batch_size=args.batch_size,
          workers=args.workers, img_size=args.img_size, smoke=args.smoke,
          device=args.device, early_stopping=args.early_stopping, accumulate=args.accumulate)


if __name__ == '__main__':
    main()
