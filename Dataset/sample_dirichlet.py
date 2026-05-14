import functools

import numpy as np

from Dataset.long_tailed import long_tail_clients
from options import args_parser
from utils.split_data import train_valid_test


def clients_indices(data_dict, args):
    batch_indices = build_non_iid_by_dirichlet(data_dict, args)
    indices_dirichlet = functools.reduce(lambda x, y: x + y, batch_indices)
    return partition_by_beta(indices_dirichlet, args.num_clients)


def partition_by_beta(v, num_client_list):
    parts = []
    i = 0
    cnt = 0
    while cnt < len(num_client_list):
        ii = i + num_client_list[cnt]
        parts.append(v[i:ii])
        i = ii
        cnt += 1
    return parts


def build_non_iid_by_dirichlet(data_dict, args):
    random_state = np.random.RandomState(args.seed)
    n_auxi_workers = 4
    clients = [n_auxi_workers, args.num_clients - n_auxi_workers]
    assert n_auxi_workers <= args.num_clients
    split_ratios = [_n_workers / args.num_clients for _n_workers in clients]

    dict1, dict2 = {}, {}
    for k, v in data_dict.items():
        idx = int(split_ratios[0] * len(v))
        dict1[k] = v[:idx]
        dict2[k] = v[idx:]
    splitted_targets = [dict1, dict2]

    idx_batch = []
    for i, targets in enumerate(splitted_targets):
        target_size = sum(len(v) for v in targets.values())
        n_workers = clients[i]
        worker_batches = [[] for _ in range(n_workers)]

        for k, v in targets.items():
            try:
                proportions = random_state.dirichlet(np.repeat(args.non_iid_alpha, n_workers))
                proportions = np.array([
                    p * (len(idx) < target_size / n_workers)
                    for p, idx in zip(proportions, worker_batches)
                ])
                proportions = proportions / proportions.sum()
                proportions = (np.cumsum(proportions) * len(v)).astype(int)[:-1]

                for idx_j, idx in zip(worker_batches, np.split(range(len(v)), proportions)):
                    for d in v[idx]:
                        idx_j.append((d, k))
            except ZeroDivisionError:
                pass
        idx_batch += worker_batches
    return idx_batch


if __name__ == '__main__':
    args = args_parser()
    data = np.load(args.data_path, allow_pickle=True).item()
    train_data, _, _ = train_valid_test(data, args)
    train_data = long_tail_clients(train_data, args)
    clients = clients_indices(train_data, args)
