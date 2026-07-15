# main.py
import argparse
from data_utils import prepare_and_save_data
# from train import train_main
from binary_train import train_main
from binary_evaluate import evaluate_on_test
# from evaluate import evaluate_on_test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preprocess', action='store_true', help='Run preprocessing')
    parser.add_argument('--train', action='store_true', help='Run training')
    parser.add_argument('--evaluate', action='store_true', help='Run evaluation')
    args = parser.parse_args()

    if args.preprocess:
        prepare_and_save_data()
    if args.train:
        train_main()
    if args.evaluate:
        evaluate_on_test()


if __name__ == "__main__":
    main()
