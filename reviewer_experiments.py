import argparse
import os
import random
import sys

import numpy as np
import torch

from dg import (
    _set_all_seeds,
    compare_ablation_components,
    compare_alpha_sensitivity,
    compare_client_count_methods,
    compare_loss_alpha_sensitivity,
    compare_methods_repeated_seeds,
    compare_num_feature_sensitivity,
    compare_robustness,
    compare_server_lr_sensitivity,
)
from options import args_parser


def _parse_reviewer_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        '--suite',
        type=str,
        default='all',
        choices=(
            'all',
            'alpha',
            'loss_alpha',
            'hyperparams',
            'splitting_and_clients',
            'costs',
            'metrics',
            'ablation',
            'robustness',
            'statistics',
        ),
    )
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--seed_list', type=str, default='1,2,3,4,5')
    parser.add_argument('--alpha_list', type=str, default='5,15,25,50')
    parser.add_argument('--loss_alpha_list', type=str, default='0.1,0.3,0.5,0.7,0.9')
    parser.add_argument('--server_lr_list', type=str, default='0.01,0.05,0.1,0.2')
    parser.add_argument('--num_feature_list', type=str, default='50,100,150')
    parser.add_argument('--client_list', type=str, default='3,6,10,20')
    reviewer_args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining
    return reviewer_args


def _float_list(text):
    return tuple(float(item.strip()) for item in text.split(',') if item.strip())


def _int_list(text):
    return tuple(int(float(item.strip())) for item in text.split(',') if item.strip())


def _prepare_args(args, quick=False):
    if quick:
        args.num_rounds = min(int(args.num_rounds), 2)
        args.server_epoch = min(int(args.server_epoch), 1)
        args.match_epoch = min(int(args.match_epoch), 1)
        args.crt_epoch = min(int(args.crt_epoch), 1)
        args.num_epochs_local_training = min(int(args.num_epochs_local_training), 1)

    if isinstance(args.device, str) and args.device.startswith('cuda') and not torch.cuda.is_available():
        args.device = 'cpu'

    os.makedirs(os.path.join(args.save_dir, 'result2'), exist_ok=True)
    return args


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def run_suite(args, reviewer_args):
    seed = int(args.seed)
    _seed_everything(seed)
    _set_all_seeds(seed)

    alpha_list = _float_list(reviewer_args.alpha_list)
    loss_alpha_list = _float_list(reviewer_args.loss_alpha_list)
    server_lr_list = _float_list(reviewer_args.server_lr_list)
    num_feature_list = _int_list(reviewer_args.num_feature_list)
    client_list = _int_list(reviewer_args.client_list)
    seed_list = _int_list(reviewer_args.seed_list)
    method_list = ('fedavg', 'fedprox', 'fedfocal', 'dg-fl')

    suites = {reviewer_args.suite}
    if reviewer_args.suite == 'all':
        suites = {
            'alpha',
            'loss_alpha',
            'hyperparams',
            'splitting_and_clients',
            'costs',
            'metrics',
            'ablation',
            'robustness',
            'statistics',
        }

    if 'alpha' in suites:
        run_args = _prepare_args(args, reviewer_args.quick)
        run_args.train_type = 'dg-fl'
        compare_alpha_sensitivity(run_args, alpha_list=alpha_list)

    if 'loss_alpha' in suites:
        run_args = _prepare_args(args, reviewer_args.quick)
        run_args.train_type = 'dg-fl'
        compare_loss_alpha_sensitivity(run_args, loss_alpha_list=loss_alpha_list)

    if 'hyperparams' in suites:
        run_args = _prepare_args(args, reviewer_args.quick)
        run_args.train_type = 'dg-fl'
        compare_server_lr_sensitivity(run_args, server_lr_list=server_lr_list)
        compare_num_feature_sensitivity(run_args, num_feature_list=num_feature_list)

    if 'splitting_and_clients' in suites or 'costs' in suites or 'metrics' in suites:
        run_args = _prepare_args(args, reviewer_args.quick)
        compare_client_count_methods(
            run_args,
            client_list=client_list,
            method_list=method_list,
        )

    if 'ablation' in suites:
        run_args = _prepare_args(args, reviewer_args.quick)
        run_args.train_type = 'dg-fl'
        compare_ablation_components(run_args)

    if 'robustness' in suites:
        run_args = _prepare_args(args, reviewer_args.quick)
        compare_robustness(run_args, method_list=method_list)

    if 'statistics' in suites:
        run_args = _prepare_args(args, reviewer_args.quick)
        compare_methods_repeated_seeds(
            run_args,
            seed_list=seed_list,
            method_list=method_list,
            metric_name='test_macro_f1',
        )


if __name__ == '__main__':
    reviewer_args = _parse_reviewer_args()
    base_args = args_parser()
    run_suite(base_args, reviewer_args)
