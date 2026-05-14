import random
import torch
import numpy as np

from dg import compare_imf_metrics
from options import args_parser


if __name__ == '__main__':
    random.seed(7)
    seed_list = [random.randint(1,1000) for _ in range(1)]
    method_list = ('fedavg', 'fedprox', 'fedfocal', 'dg-fl')
    all_method_metrics = {}
    for seed in seed_list:
        torch.manual_seed(seed)  # cpu
        torch.cuda.manual_seed(seed)  # gpu
        np.random.seed(seed)  # numpy
        random.seed(seed)  # random and transforms
        torch.backends.cudnn.deterministic = True  # cudnn
        for method in method_list:
            args = args_parser()
            args.seed = seed
            args.train_type = method
            print('Running IMF sweep for method:', method)
            metrics = compare_imf_metrics(
                args,
                imf_list=(5, 15, 25, 50),
                fixed_split_seed=42,
                fixed_training_seed=42,
                fixed_init_seed=42,
            )
            all_method_metrics.setdefault(method, []).append(metrics)
