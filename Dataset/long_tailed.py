import random


def _get_sig_num_per_cls(args):
    sig_max = args.max_samples
    sig_num_per_cls = []
    for class_idx in range(args.num_classes):
        num = sig_max / (args.alpha ** (class_idx / (args.num_classes - 1.0)))
        sig_num_per_cls.append(int(num))
    return sig_num_per_cls


def long_tail_clients(data_dict, args):
    sig_num_per_class = _get_sig_num_per_cls(args)
    list_clients_indices = {}
    classes = list(range(args.num_classes))
    for class_idx, sig_num in zip(classes, sig_num_per_class):
        idx = list(range(sig_num))
        random.shuffle(idx)
        list_clients_indices[class_idx] = data_dict[class_idx][idx]
    return list_clients_indices
