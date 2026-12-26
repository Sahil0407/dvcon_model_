"""Short end-to-end test of all 14 tasks. Not a production training run."""
from train import train

if __name__ == '__main__':
    train(smoke=True)
