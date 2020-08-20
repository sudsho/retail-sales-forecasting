"""Top-level CLI to train + evaluate a model.

Examples:
    python run.py train --config configs/default.yaml
    python run.py compare --store 1 --dept 1 --horizon 12
"""
import argparse
import sys

from src import train as train_module
from src import compare as compare_module


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)

    p_train = sub.add_parser('train')
    p_train.add_argument('--config', default='configs/default.yaml')
    p_train.add_argument('--out', default='models')

    p_cmp = sub.add_parser('compare')
    p_cmp.add_argument('--store', type=int, default=1)
    p_cmp.add_argument('--dept', type=int, default=1)
    p_cmp.add_argument('--horizon', type=int, default=12)
    p_cmp.add_argument('--folds', type=int, default=4)

    args = p.parse_args()

    if args.cmd == 'train':
        train_module.run(args.config, args.out)
    elif args.cmd == 'compare':
        out = compare_module.compare(args.store, args.dept, args.horizon, args.folds)
        print(out.to_string(index=False))
    else:
        sys.exit('unknown cmd')


if __name__ == '__main__':
    main()
