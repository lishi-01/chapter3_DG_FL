import copy
import json
import os
import random
import sys
import time
from contextlib import contextmanager

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
from torch import no_grad, unsqueeze
from torch.nn import CrossEntropyLoss
from torch.optim import SGD
from torch.utils.data.dataloader import DataLoader
from torch.utils.data.dataset import TensorDataset

from Dataset.dataset import get_class_num
from Dataset.long_tailed import long_tail_clients
from Dataset.sample_dirichlet import partition_by_beta
from options import args_parser
from Dataset.match_loss import match_loss

from utils.split_data import train_valid_test
from utils.dataset import dict2dataset, MyDataset
from model.sit import SiT
from focal_loss import focal_loss


def _set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


@contextmanager
def _torch_seed_context(seed, device):
    # Isolate initialization randomness so training RNG states stay fixed across runs.
    use_cuda = isinstance(device, str) and device.startswith('cuda') and torch.cuda.is_available()
    cuda_devices = [torch.cuda.current_device()] if use_cuda else []
    with torch.random.fork_rng(devices=cuda_devices, enabled=True):
        torch.manual_seed(seed)
        if use_cuda:
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        yield


def _get_arg(args, name, default):
    return getattr(args, name, default)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def _state_dict_nbytes(state_dict):
    total = 0
    for value in state_dict.values():
        if torch.is_tensor(value):
            total += int(value.numel() * value.element_size())
    return total


def _gradient_nbytes(gradient_dict):
    if gradient_dict is None:
        return 0

    total = 0
    for gradients in gradient_dict.values():
        for value in gradients:
            if torch.is_tensor(value):
                total += int(value.numel() * value.element_size())
    return total


def _is_dg_train_type(train_type):
    return str(train_type) in ('dg-fl', 'dg-fl-no-gm', 'dg-fl-no-crt')


def _use_gradient_matching(args):
    return _is_dg_train_type(args.train_type) and args.train_type != 'dg-fl-no-gm' and not _get_arg(args, 'disable_gradient_matching', False)


def _use_classifier_recalibration(args):
    return _is_dg_train_type(args.train_type) and args.train_type != 'dg-fl-no-crt' and not _get_arg(args, 'disable_classifier_recalibration', False)


def _select_active_clients(args, round_idx, num_clients):
    client_fraction = float(_get_arg(args, 'client_fraction', 1.0))
    client_fraction = min(1.0, max(client_fraction, 0.0))
    if client_fraction >= 1.0:
        return list(range(num_clients))

    num_active = max(1, int(np.ceil(client_fraction * num_clients)))
    rng = np.random.RandomState(int(args.seed) * 1000003 + int(round_idx))
    return sorted(rng.choice(np.arange(num_clients), size=num_active, replace=False).tolist())


def _select_adversarial_clients(args, num_clients):
    ratio = float(_get_arg(args, 'adversarial_ratio', 0.0))
    ratio = min(1.0, max(ratio, 0.0))
    count = int(np.floor(ratio * num_clients))
    if count <= 0:
        return set()

    rng = np.random.RandomState(int(args.seed) + 2027)
    return set(rng.choice(np.arange(num_clients), size=count, replace=False).tolist())


def _poison_state_dict(local_params, global_params, args):
    attack_type = str(_get_arg(args, 'adversarial_attack', 'sign_flip'))
    attack_scale = float(_get_arg(args, 'adversarial_scale', 5.0))
    poisoned = copy.deepcopy(local_params)

    for name, value in poisoned.items():
        if not torch.is_tensor(value) or not torch.is_floating_point(value):
            continue
        if attack_type == 'gaussian':
            std = torch.std(value.detach()).clamp_min(1e-6)
            poisoned[name] = value + attack_scale * std * torch.randn_like(value)
        else:
            poisoned[name] = global_params[name] + attack_scale * (global_params[name] - value)
    return poisoned


def _client_class_counts(train_datasets, num_classes):
    counts = []
    for one_client in train_datasets:
        counts.append([int(len(one_client.get(c, []))) for c in range(num_classes)])
    return counts


def _paired_ttest(x_values, y_values):
    x_values = np.asarray(x_values, dtype=np.float64)
    y_values = np.asarray(y_values, dtype=np.float64)
    diff = x_values - y_values
    mean_diff = float(np.mean(diff))
    if len(diff) < 2:
        return {'t_statistic': float('nan'), 'p_value': float('nan'), 'mean_difference': mean_diff}

    std_diff = float(np.std(diff, ddof=1))
    if std_diff == 0.0:
        t_stat = float('inf') if mean_diff != 0.0 else 0.0
    else:
        t_stat = float(mean_diff / (std_diff / np.sqrt(len(diff))))

    try:
        from scipy import stats
        p_value = float(stats.ttest_rel(x_values, y_values).pvalue)
    except Exception:
        p_value = float('nan')

    return {'t_statistic': t_stat, 'p_value': p_value, 'mean_difference': mean_diff}


def _flatten_classifier_gradient(grad_list):
    return torch.cat([g.detach().reshape(-1) for g in grad_list], dim=0)


def _compute_alignment_stats(list_clients_gradient, num_classes):
    alignments = []
    for class_idx in range(num_classes):
        class_grads = []
        for one_client_grad in list_clients_gradient:
            if one_client_grad is None:
                continue
            if class_idx in one_client_grad and len(one_client_grad[class_idx]) != 0:
                class_grads.append(_flatten_classifier_gradient(one_client_grad[class_idx]))

        if len(class_grads) == 0:
            continue

        class_stack = torch.stack(class_grads, dim=0)
        class_mean = torch.mean(class_stack, dim=0)
        class_mean_norm = torch.norm(class_mean)
        for grad_vec in class_grads:
            grad_norm = torch.norm(grad_vec)
            denom = (grad_norm * class_mean_norm).clamp_min(1e-12)
            cos_sim = torch.sum(grad_vec * class_mean) / denom
            alignments.append(float(cos_sim.detach().cpu()))

    if len(alignments) == 0:
        return float('nan'), float('nan')

    alignments = np.asarray(alignments, dtype=np.float64)
    return float(np.mean(alignments)), float(np.var(alignments))


def _compute_metrics_from_confusion(confusion, minority_class=None):
    num_classes = int(confusion.shape[0])
    total = int(np.sum(confusion))
    tp = np.diag(confusion).astype(np.float64)
    support = np.sum(confusion, axis=1).astype(np.float64)
    predicted = np.sum(confusion, axis=0).astype(np.float64)

    recall = np.full(num_classes, np.nan, dtype=np.float64)
    precision = np.full(num_classes, np.nan, dtype=np.float64)
    f1 = np.full(num_classes, np.nan, dtype=np.float64)

    recall_mask = support > 0
    precision_mask = predicted > 0
    recall[recall_mask] = tp[recall_mask] / support[recall_mask]
    precision[precision_mask] = tp[precision_mask] / predicted[precision_mask]

    f1_mask = (~np.isnan(recall)) & (~np.isnan(precision)) & ((recall + precision) > 0)
    f1[f1_mask] = 2.0 * recall[f1_mask] * precision[f1_mask] / (recall[f1_mask] + precision[f1_mask])

    accuracy = float(np.sum(tp) / total) if total > 0 else float('nan')
    macro_recall = float(np.nanmean(recall)) if np.any(~np.isnan(recall)) else float('nan')
    macro_f1 = float(np.nanmean(f1)) if np.any(~np.isnan(f1)) else float('nan')

    minority_recall = float('nan')
    if minority_class is not None and 0 <= int(minority_class) < num_classes:
        minority_recall = float(recall[int(minority_class)])

    return {
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'macro_recall': macro_recall,
        'minority_class_recall': minority_recall,
        'per_class_recall': recall,
        'per_class_f1': f1,
        'confusion_matrix': confusion,
    }


class Global(object):
    def __init__(self,
                 num_classes: int,
                 device: str,
                 args,
                 num_of_feature,
                 init_seed):
        self.device = device
        self.num_classes = num_classes
        self.num_of_feature = num_of_feature
        with _torch_seed_context(init_seed, args.device):
            self.balanced_feature = torch.randn(size=(args.num_classes * self.num_of_feature, 128), dtype=torch.float,
                                           requires_grad=True, device=args.device)
        self.balanced_label = torch.tensor([np.ones(self.num_of_feature) * i for i in range(args.num_classes)], dtype=torch.long,
                                      requires_grad=False, device=args.device).view(-1)  # [0,0,0, 1,1,1, ..., 9,9,9]
        self.criterion = CrossEntropyLoss().to(args.device)

        with _torch_seed_context(init_seed, args.device):
            self.global_model = SiT(sig_size=1024, patch_size=16, embed_dim=128, num_heads=1, mlp_dim=128,
                                      num_classes=args.num_classes, k_blocks=1).to(self.device)
            self.global_classifier = nn.Linear(128, args.num_classes).to(args.device)  #更新平衡特征
        
        self.feature_optim = SGD([self.balanced_feature, ], lr=args.lr_feature)  # optimizer_img for synthetic data
        self.global_classifier_optim = SGD(self.global_classifier.parameters(), lr=args.lr_net)

        # 联合优化
        # self.optimizer_feat_fier = SGD([{'params':self.balanced_feature}, {'params': self.global_classifier.parameters()}], lr=args.lr_feature)  # optimizer_img for synthetic data
        # self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer_feat_fier, step_size=5, gamma=0.1, last_epoch=-1)

    def update_balanced_feature(self, args, list_clients_gradient):
        self.global_classifier.train()
        net_global_parameters = list(self.global_classifier.parameters())
        gw_real_all = {class_index: [] for class_index in range(self.num_classes)}
        for gradient_one in list_clients_gradient:
            if gradient_one is None:
                continue
            for class_num, gradient in gradient_one.items():
                gw_real_all[class_num].append(gradient)
        gw_real_avg = {class_index: [] for class_index in range(args.num_classes)}
        
        # aggregate the real feature gradients
        for i in range(args.num_classes):
            gw_real_temp = []
            list_one_class_client_gradient = gw_real_all[i]
            if len(list_one_class_client_gradient) != 0:
                weight_temp = 1.0 / len(list_one_class_client_gradient)
                for name_param in range(2):
                    list_values_param = []
                    for one_gradient in list_one_class_client_gradient:
                        list_values_param.append(one_gradient[name_param] * weight_temp)
                    value_global_param = sum(list_values_param)
                    gw_real_temp.append(value_global_param)
                gw_real_avg[i] = gw_real_temp
        
        # update the federated features.
        loss_alpha = float(_get_arg(args, 'loss_alpha', 0.5))
        loss_alpha = min(max(loss_alpha, 0.0), 1.0)
        for _ in range(args.match_epoch):
            loss_match = torch.tensor(0.0).to(args.device)
            loss_ce = torch.tensor(0.0).to(args.device)
            active_classes = 0
            for c in range(args.num_classes):
                if len(gw_real_avg[c]) != 0:
                    balanced_feature = self.balanced_feature[c * self.num_of_feature:(c + 1) * self.num_of_feature].reshape((self.num_of_feature, 128))
                    lab_syn = torch.ones((self.num_of_feature,), device=args.device, dtype=torch.long) * c
                    output_syn = self.global_classifier(balanced_feature)
                    loss_syn = self.criterion(output_syn, lab_syn)
                    gw_syn = torch.autograd.grad(loss_syn, net_global_parameters, create_graph=True)
                    loss_match += match_loss(gw_syn, gw_real_avg[c], args)
                    loss_ce += loss_syn
                    active_classes += 1
            if active_classes > 0:
                loss_ce = loss_ce / active_classes
            loss_feature = loss_alpha * loss_match + (1.0 - loss_alpha) * loss_ce
            self.feature_optim.zero_grad()
            loss_feature.backward()
            self.feature_optim.step()

    def update_classifier(self, args, fedavg_params):
        balanced_feature_train_ft = copy.deepcopy(self.balanced_feature.detach())
        balanced_label_train_ft = copy.deepcopy(self.balanced_label.detach())
        dst_train_syn_ft = TensorDataset(balanced_feature_train_ft, balanced_label_train_ft)
        trainloader_ft = DataLoader(dataset=dst_train_syn_ft,
                                    batch_size=args.batch_size_local_training,
                                    shuffle=True)       
        self.global_classifier.train()
        for _ in range(args.crt_epoch):
            for data_batch in trainloader_ft:
                sigs, labels = data_batch
                sigs, labels = sigs.to(self.device), labels.to(self.device)
                outputs = self.global_classifier(sigs)
                loss_net = self.criterion(outputs, labels)
                self.global_classifier_optim.zero_grad()
                loss_net.backward()
                self.global_classifier_optim.step()
        
        self.global_classifier.eval()
        feature_net_params = self.global_classifier.state_dict()
        for name_param in reversed(fedavg_params):
            if name_param == 'classifier.bias':
                fedavg_params[name_param] = feature_net_params['bias']
            if name_param == 'classifier.weight':
                fedavg_params[name_param] = feature_net_params['weight']
                break
        return copy.deepcopy(fedavg_params)

    def fedavg(self, list_dicts_local_params: list, list_nums_local_data: list):
        # fedavg
        fedavg_global_params = copy.deepcopy(list_dicts_local_params[0])
        for name_param in list_dicts_local_params[0]:
            list_values_param = []
            for dict_local_params, num_local_data in zip(list_dicts_local_params, list_nums_local_data):
                list_values_param.append(dict_local_params[name_param] * num_local_data)
            value_global_param = sum(list_values_param) / sum(list_nums_local_data)
            fedavg_global_params[name_param] = value_global_param
        return fedavg_global_params

    def global_eval(self, fedavg_params, data_test, batch_size_test):
        metrics = self.global_eval_metrics(fedavg_params, data_test, batch_size_test)
        return float(metrics['accuracy'])

    def global_eval_metrics(self, fedavg_params, dataset, batch_size_test, minority_class=None):
        self.global_model.load_state_dict(fedavg_params)
        self.global_model.eval()

        confusion = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        with no_grad():
            data_loader = DataLoader(dataset, batch_size_test)
            for data_batch in data_loader:
                sigs, labels = data_batch
                sigs, labels = sigs.to(self.device), labels.to(self.device)
                outputs = self.global_model(sigs)
                predicts = torch.max(outputs, -1)[1]

                predicts_cpu = predicts.cpu().numpy().astype(np.int64)
                labels_cpu = labels.cpu().numpy().astype(np.int64)
                np.add.at(confusion, (labels_cpu, predicts_cpu), 1)

        metrics = _compute_metrics_from_confusion(confusion, minority_class=minority_class)
        return metrics

    def global_eval_detail(self, fedavg_params, dataset, batch_size_test):
        metrics = self.global_eval_metrics(fedavg_params, dataset, batch_size_test)
        return float(metrics['accuracy']), metrics['per_class_recall']

    def download_params(self):
        return self.global_model.state_dict()
    

class Local(object):
    def __init__(self,
                 args,
                 data_client,
                 class_list=None,
                 client_id=0):
        self.data_client = data_client
        self.device = args.device
        self.class_compose = class_list
        self.client_id = int(client_id)
        self.criterion = CrossEntropyLoss().to(args.device)
        self.focal_loss = focal_loss().to(self.device)
        self.local_model = SiT(sig_size=1024, patch_size=16, embed_dim=128, num_heads=1, mlp_dim=128,
                                  num_classes=args.num_classes, k_blocks=1).to(self.device)
        self.optimizer = SGD(self.local_model.parameters(), lr=args.lr_local_training)

    @staticmethod
    def get_sigs(sigs_all, indices_class, c, n):  # get random n sigs from class c
        idx_shuffle = np.random.permutation(indices_class[c])[:n]
        return sigs_all[idx_shuffle]

    def _apply_training_noise(self, args, sigs, labels):
        feature_noise_std = float(_get_arg(args, 'feature_noise_std', 0.0))
        if feature_noise_std > 0.0:
            sigs = sigs + feature_noise_std * torch.randn_like(sigs)

        label_noise_rate = float(_get_arg(args, 'label_noise_rate', 0.0))
        if label_noise_rate > 0.0 and args.num_classes > 1:
            labels = labels.clone()
            noisy_mask = torch.rand(labels.shape, device=labels.device) < label_noise_rate
            offsets = torch.randint(1, args.num_classes, labels.shape, device=labels.device)
            labels[noisy_mask] = (labels[noisy_mask] + offsets[noisy_mask]) % args.num_classes

        return sigs, labels

    def _num_local_epochs(self, args):
        base_epochs = int(args.num_epochs_local_training)
        jitter = float(_get_arg(args, 'local_epoch_jitter', 0.0))
        if jitter <= 0.0:
            return base_epochs

        jitter = min(jitter, 0.95)
        rng = np.random.RandomState(int(args.seed) * 9176 + self.client_id)
        scale = rng.uniform(1.0 - jitter, 1.0 + jitter)
        return max(1, int(round(base_epochs * scale)))

    def compute_gradient(self, args, global_params):
    # compute C^k
        list_class, per_class_compose = get_class_num(self.class_compose)  # class组成
        sigs_all = []
        labels_all = []
        indices_class = {class_index: [] for class_index in range(args.num_classes)}
        sigs_all = [unsqueeze(self.data_client[i][0], dim=0) for i in range(len(self.data_client))]
        labels_all = [self.data_client[i][1].item() for i in range(len(self.data_client))]
        for i, lab in enumerate(labels_all):
            indices_class[lab].append(i)
        sigs_all = torch.cat(sigs_all, dim=0).to(args.device)
        labels_all = torch.tensor(labels_all, dtype=torch.long, device=args.device)
        self.local_model.load_state_dict(global_params)

        self.local_model.eval()
        self.local_model.classifier.train()
        net_parameters = list(self.local_model.classifier.parameters())
        criterion = CrossEntropyLoss().to(args.device)
        # gradients of all classes
        truth_gradient_all = {index: [] for index in list_class}
        truth_gradient_avg = {index: [] for index in list_class}

        # choose to repeat 10 times
        for _ in range(10):
            for c, _ in zip(list_class, per_class_compose):
                img_real = self.get_sigs(sigs_all, indices_class, c, args.batch_real)
                lab_real = torch.ones((img_real.shape[0],), device=args.device, dtype=torch.long) * c
                output_real = self.local_model(img_real)
                loss_real = criterion(output_real, lab_real)
                
                # compute the real feature gradients of class c
                gw_real = torch.autograd.grad(loss_real, net_parameters)
                gw_real = list((_.detach().clone() for _ in gw_real))
                truth_gradient_all[c].append(gw_real)

        for i in list_class:
            gw_real_temp = []
            gradient_all = truth_gradient_all[i]
            weight = 1.0 / len(gradient_all)
            for name_param in range(len(gradient_all[0])):
                list_values_param = []
                for client_one in gradient_all:
                    list_values_param.append(client_one[name_param] * weight)
                value_global_param = sum(list_values_param)
                gw_real_temp.append(value_global_param)
            # the real feature gradients of all classes
            truth_gradient_avg[i] = gw_real_temp
        return truth_gradient_avg

    def local_train(self, args, global_params):
        self.local_model.load_state_dict(global_params)
        self.local_model.train()
        for _ in range(self._num_local_epochs(args)):
            data_loader = DataLoader(dataset=self.data_client,
                                     batch_size=args.batch_size_local_training,
                                     shuffle=True)
            for data_batch in data_loader:
                sigs, labels = data_batch
                sigs, labels = sigs.to(self.device), labels.to(self.device)
                sigs, labels = self._apply_training_noise(args, sigs, labels)
                outputs = self.local_model(sigs)
                loss = self.criterion(outputs, labels)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
        return self.local_model.state_dict()
    
    def fedprox_train(self, args, global_params):
        # global_model = copy.deepcopy(global_params)
        self.local_model.load_state_dict(global_params)
        self.local_model.train()
        for _ in range(self._num_local_epochs(args)):
            data_loader = DataLoader(dataset=self.data_client,
                                batch_size=args.batch_size_local_training,
                                shuffle=True)
            for data_batch in data_loader:
                sigs, labels = data_batch
                sigs, labels = sigs.to(self.device), labels.to(self.device)
                sigs, labels = self._apply_training_noise(args, sigs, labels)
                outputs = self.local_model(sigs)
                proximal_term = 0.0
                for w, wt in zip(self.local_model.parameters(), global_params.values()):
                    proximal_term += (w - wt).norm(2)
                loss = self.criterion(outputs, labels) + (args.mu / 2) * proximal_term
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
        return self.local_model.state_dict()
    
    def fed_focal_loss(self, args, global_params):
        self.local_model.load_state_dict(global_params)
        self.local_model.train()
        for _ in range(self._num_local_epochs(args)):
            data_loader = DataLoader(dataset=self.data_client,
                                batch_size=args.batch_size_local_training,
                                shuffle=True)
            for data_batch in data_loader:
                sigs, labels = data_batch
                sigs, labels = sigs.to(self.device), labels.to(self.device)
                sigs, labels = self._apply_training_noise(args, sigs, labels)
                outputs = self.local_model(sigs)
                loss = self.focal_loss(outputs, labels)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
        return self.local_model.state_dict()
    

def _prepare_data_bundle(args):
    data = np.load(args.data_path, allow_pickle=True).item()

    train_data, valid_data, test_data = train_valid_test(data, args)
    valid_data = MyDataset(dict2dataset(valid_data))
    test_data = MyDataset(dict2dataset(test_data))

    train_data = long_tail_clients(train_data, args)
    print('total train samples:')
    print([len(data_one) for data_one in train_data.values()])

    train_datasets = [{} for _ in range(args.num_clients)]
    part_dataset = {}

    def _build_client_quota(total_samples, num_clients, beta):
        if num_clients <= 1:
            return [int(total_samples)]

        beta = float(beta)
        if beta <= 0:
            beta = 1.0

        if num_clients == 1:
            raw_weights = [1.0]
        else:
            raw_weights = [1.0 / (beta ** (i / (num_clients - 1.0))) for i in range(num_clients)]

        weight_sum = float(sum(raw_weights))
        raw_quota = [total_samples * (w / weight_sum) for w in raw_weights]
        base_quota = [int(np.floor(v)) for v in raw_quota]

        remainder = int(total_samples - sum(base_quota))
        if remainder > 0:
            frac_index = sorted(
                [(raw_quota[i] - base_quota[i], i) for i in range(num_clients)],
                key=lambda x: x[0],
                reverse=True,
            )
            for _, idx in frac_index[:remainder]:
                base_quota[idx] += 1
        return base_quota

    for k, v in train_data.items():
        quota = _build_client_quota(len(v), args.num_clients, args.beta)
        shift = int(k % args.num_clients)
        quota = quota[shift:] + quota[:shift]
        part_dataset[k] = partition_by_beta(v, quota)

    for j in range(args.num_clients):
        for k, data_one in part_dataset.items():
            train_datasets[j][k] = data_one[j]

    class_total_samples = np.array([len(train_data[c]) for c in range(args.num_classes)])
    minority_class = int(np.argmin(class_total_samples))

    return {
        'train_datasets': train_datasets,
        'valid_data': valid_data,
        'test_data': test_data,
        'minority_class': minority_class,
        'client_class_counts': _client_class_counts(train_datasets, args.num_classes),
        'class_total_samples': class_total_samples,
        'split_protocol': {
            'split_seed': int(args.seed),
            'train_valid_test_ratio': [0.6, 0.2, 0.2],
            'long_tail_imbalance_factor_alpha': float(args.alpha),
            'cross_client_quantity_skew_beta': float(args.beta),
            'num_clients': int(args.num_clients),
            'train_number_per_class_before_long_tail': int(args.train_number),
            'valid_number_per_class': int(args.valid_number),
            'test_number_per_class': int(args.test_number),
        },
    }


def _normalize_runtime_args(args):
    chapter3_root = os.path.dirname(os.path.abspath(__file__))
    workspace_root = os.path.dirname(chapter3_root)

    if args.dataset == 'mfpt':
        local_mfpt_path = os.path.join(workspace_root, 'dataset_thesis', 'mfpt_rate_0.6_chapter3.npy')
        if os.path.exists(local_mfpt_path):
            args.data_path = local_mfpt_path
        else:
            args.data_path = os.path.join('dataset_thesis', 'mfpt_rate_0.6_chapter3.npy')

    if not os.path.exists(args.data_path):
        local_foxconn_path = os.path.join(workspace_root, 'dataset_thesis', 'foxconn_chapter2.npy')
        if os.path.exists(local_foxconn_path):
            args.data_path = local_foxconn_path

    if (not hasattr(args, 'save_dir')) or (not args.save_dir) or (not os.path.exists(args.save_dir)):
        args.save_dir = chapter3_root

    if isinstance(args.device, str) and args.device.startswith('cuda') and (not torch.cuda.is_available()):
        args.device = 'cpu'

    return chapter3_root, workspace_root


def DG(args, return_metrics=False, fixed_data_bundle=None, training_seed=None, init_seed=None):
    _normalize_runtime_args(args)

    if training_seed is not None:
        _set_all_seeds(int(training_seed))
    if init_seed is None:
        init_seed = int(args.seed)

    print(
        'dataset:{dataset}, train_type:{tt}, load:{load}\n'
        'alpha:{alpha}, beta:{beta}, num_classes:{num_class}, num_clients:{num_client}\n'.format(
            dataset = args.dataset,
            tt = args.train_type,
            load = args.load,
            alpha = args.alpha, beta=args.beta,
            num_class = args.num_classes, num_client = args.num_clients))
    
    local_models = []

    if fixed_data_bundle is None:
        data_bundle = _prepare_data_bundle(args)
    else:
        data_bundle = fixed_data_bundle

    train_datasets = data_bundle['train_datasets']
    valid_data = data_bundle['valid_data']
    test_data = data_bundle['test_data']
    minority_class = data_bundle['minority_class']
    client_class_counts = data_bundle.get('client_class_counts', _client_class_counts(train_datasets, args.num_classes))
    split_protocol = data_bundle.get('split_protocol', {})

    # show clients data distribution
    for i in range(args.num_clients):
        print('client:{}'.format(i), *([len(data) for data in train_datasets[i].values()]))

    for i in range(args.num_clients):
        class_list = [len(data) for data in train_datasets[i].values()]
        data_client = MyDataset(dict2dataset(train_datasets[i]))
        local_models.append(Local(args=args, data_client=data_client, class_list=class_list, client_id=i))

    global_model = Global(num_classes=args.num_classes,
                          device=args.device,
                          args=args,
                          num_of_feature=args.num_of_feature,
                          init_seed=init_seed)

    valid_acc = 0.0
    test_params = copy.deepcopy(global_model.download_params())
    best_round = 0
    best_alignment_mean = float('nan')
    best_alignment_var = float('nan')
    best_validation_metrics = {
        'accuracy': float('nan'),
        'macro_f1': float('nan'),
        'macro_recall': float('nan'),
        'minority_class_recall': float('nan'),
    }
    server_training_time_sec = 0.0
    server_aggregation_time_sec = 0.0
    server_optimization_time_sec = 0.0
    local_training_time_sec = 0.0
    communication_cost = {
        'download_bytes': 0,
        'upload_model_bytes': 0,
        'upload_gradient_bytes': 0,
        'total_bytes': 0,
    }
    adversarial_clients = _select_adversarial_clients(args, args.num_clients)
    list_clients_gradient = [None for _ in range(args.num_clients)]
    list_dicts_local_params = [None for _ in range(args.num_clients)]
    list_nums_local_data = [0 for _ in range(args.num_clients)]
    for r in tqdm(range(1, args.num_rounds+1), desc='server-training'):
        global_params = global_model.download_params()
        active_client_ids = _select_active_clients(args, r, args.num_clients)
        active_client_set = set(active_client_ids)
        round_model_bytes = _state_dict_nbytes(global_params)
        communication_cost['download_bytes'] += round_model_bytes * len(active_client_ids)
        active_local_params = []
        active_local_sizes = []
        list_clients_gradient = [None for _ in range(args.num_clients)]

        for client in range(args.num_clients):
            list_nums_local_data[client] = len(local_models[client].data_client)
            if client not in active_client_set or list_nums_local_data[client] == 0:
                list_dicts_local_params[client] = None
                list_clients_gradient[client] = None
                continue

            local_start = time.perf_counter()
            if _is_dg_train_type(args.train_type):
                if _use_gradient_matching(args):
                    truth_gradient = local_models[client].compute_gradient(args, copy.deepcopy(global_params))
                    list_clients_gradient[client] = copy.deepcopy(truth_gradient)
                    communication_cost['upload_gradient_bytes'] += _gradient_nbytes(truth_gradient)
                local_params = local_models[client].local_train(args, copy.deepcopy(global_params))

            elif args.train_type == 'fedprox':
                local_params = local_models[client].fedprox_train(args, copy.deepcopy(global_params))

            elif args.train_type == 'fedfocal':
                local_params = local_models[client].fed_focal_loss(args, copy.deepcopy(global_params))

            elif  args.train_type == 'fedavg':
                local_params = local_models[client].local_train(args, copy.deepcopy(global_params))
            else:
                raise TypeError("it's not a right train type!")

            local_training_time_sec += (time.perf_counter() - local_start)
            if client in adversarial_clients:
                local_params = _poison_state_dict(local_params, global_params, args)

            list_dicts_local_params[client] = (copy.deepcopy(local_params))
            communication_cost['upload_model_bytes'] += _state_dict_nbytes(local_params)
            active_local_params.append(copy.deepcopy(local_params))
            active_local_sizes.append(list_nums_local_data[client])

        if _is_dg_train_type(args.train_type):
            round_alignment_mean, round_alignment_var = _compute_alignment_stats(list_clients_gradient, args.num_classes)
        else:
            round_alignment_mean, round_alignment_var = float('nan'), float('nan')
        
        # aggregating local models with FedAvg
        if len(active_local_params) == 0:
            raise RuntimeError('No active clients with training data in this round.')

        server_round_start = time.perf_counter()
        fedavg_params = global_model.fedavg(active_local_params, active_local_sizes)
        server_aggregation_time_sec += (time.perf_counter() - server_round_start)
        if _is_dg_train_type(args.train_type):
            server_opt_start = time.perf_counter()
            for _ in range(args.server_epoch):
                if _use_gradient_matching(args):
                    global_model.update_balanced_feature(args, list_clients_gradient)
                if _use_classifier_recalibration(args):
                    fedavg_params = global_model.update_classifier(args, copy.deepcopy(fedavg_params))
            server_optimization_time_sec += (time.perf_counter() - server_opt_start)
        
        global_model.global_model.load_state_dict(copy.deepcopy(fedavg_params))
        # global eval
        valid_metrics = global_model.global_eval_metrics(
            fedavg_params,
            valid_data,
            args.batch_size_test,
            minority_class=minority_class,
        )
        train_acc = float(valid_metrics['accuracy'])
        if train_acc >= valid_acc:
            test_params = fedavg_params
            valid_acc = train_acc
            best_round = r
            best_alignment_mean = round_alignment_mean
            best_alignment_var = round_alignment_var
            best_validation_metrics = {
                'accuracy': float(valid_metrics['accuracy']),
                'macro_f1': float(valid_metrics['macro_f1']),
                'macro_recall': float(valid_metrics['macro_recall']),
                'minority_class_recall': float(valid_metrics['minority_class_recall']),
            }
        server_training_time_sec = server_aggregation_time_sec + server_optimization_time_sec
        tqdm.write(
            "Method:{}, valid acc:{:.2f}%, valid macro-f1:{:.2f}%, valid macro-recall:{:.2f}%, valid minority-recall:{:.2f}%".format(
                args.train_type,
                100 * train_acc,
                100 * float(valid_metrics['macro_f1']),
                100 * float(valid_metrics['macro_recall']),
                100 * float(valid_metrics['minority_class_recall']),
            )
        )

    # global test
    test_metrics = global_model.global_eval_metrics(
        test_params,
        test_data,
        args.batch_size_test,
        minority_class=minority_class,
    )
    test_acc = float(test_metrics['accuracy'])
    print(
        "method:{}, test accuracy:{:.2f}%, test macro-f1:{:.2f}%, test macro-recall:{:.2f}%, test minority-recall:{:.2f}%".format(
            args.train_type,
            100 * test_acc,
            100 * float(test_metrics['macro_f1']),
            100 * float(test_metrics['macro_recall']),
            100 * float(test_metrics['minority_class_recall']),
        )
    )
    save_model_name = str(args.seed) + '-' + args.dataset + '-' +  args.load + '-' + 'alpha-{}-beta-{}.pth'.format(args.alpha, args.beta)
    weight_save_path = os.path.join(args.save_dir, 'checkpoint2', save_model_name)
    os.makedirs(os.path.dirname(weight_save_path), exist_ok=True)
    torch.save(test_params, weight_save_path)

    communication_cost['total_bytes'] = (
        communication_cost['download_bytes']
        + communication_cost['upload_model_bytes']
        + communication_cost['upload_gradient_bytes']
    )
    metrics = {
        'seed': int(args.seed),
        'init_seed': int(init_seed),
        'training_seed': None if training_seed is None else int(training_seed),
        'experiment_config': _jsonable(vars(args)),
        'split_protocol': split_protocol,
        'client_class_counts': client_class_counts,
        'train_type': args.train_type,
        'dataset': args.dataset,
        'load': args.load,
        'alpha': float(args.alpha),
        'beta': float(args.beta),
        'loss_alpha': float(_get_arg(args, 'loss_alpha', 0.5)),
        'num_of_feature': int(args.num_of_feature),
        'minority_class': minority_class,
        'mean_alignment': best_alignment_mean,
        'variance': best_alignment_var,
        'validation_accuracy': float(best_validation_metrics['accuracy']),
        'validation_macro_f1': float(best_validation_metrics['macro_f1']),
        'validation_macro_recall': float(best_validation_metrics['macro_recall']),
        'minority_class_recall': float(best_validation_metrics['minority_class_recall']),
        'validation_minority_class_recall': float(best_validation_metrics['minority_class_recall']),
        'test_accuracy': float(test_acc),
        'test_macro_f1': float(test_metrics['macro_f1']),
        'test_macro_recall': float(test_metrics['macro_recall']),
        'test_minority_class_recall': float(test_metrics['minority_class_recall']),
        'test_per_class_recall': test_metrics['per_class_recall'],
        'test_per_class_f1': test_metrics['per_class_f1'],
        'test_confusion_matrix': test_metrics['confusion_matrix'],
        'best_round': int(best_round),
        'server_training_time_sec': float(server_training_time_sec),
        'server_aggregation_time_sec': float(server_aggregation_time_sec),
        'server_optimization_time_sec': float(server_optimization_time_sec),
        'local_training_time_sec': float(local_training_time_sec),
        'communication_cost': communication_cost,
        'client_fraction': float(_get_arg(args, 'client_fraction', 1.0)),
        'local_epoch_jitter': float(_get_arg(args, 'local_epoch_jitter', 0.0)),
        'label_noise_rate': float(_get_arg(args, 'label_noise_rate', 0.0)),
        'feature_noise_std': float(_get_arg(args, 'feature_noise_std', 0.0)),
        'adversarial_ratio': float(_get_arg(args, 'adversarial_ratio', 0.0)),
        'adversarial_clients': sorted([int(c) for c in adversarial_clients]),
    }

    if return_metrics:
        return metrics
    return test_acc


def compare_beta_non_iid(args, beta_list=(0.1, 0.5, 1.0)):
    all_metrics = []
    for beta in beta_list:
        exp_args = copy.deepcopy(args)
        exp_args.beta = float(beta)
        metrics = DG(exp_args, return_metrics=True)
        all_metrics.append(metrics)

    print('\nBeta sweep results:')
    print('beta\ttest_acc\ttest_macro_f1\ttest_macro_recall\ttest_minority_recall')
    for item in all_metrics:
        print('{:.1f}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}'.format(
            item['beta'],
            item['test_accuracy'],
            item['test_macro_f1'],
            item['test_macro_recall'],
            item['test_minority_class_recall']))

    save_dir = os.path.join(args.save_dir, 'result2')
    os.makedirs(save_dir, exist_ok=True)

    save_name = '{}-{}-{}-beta-sweep-{}.json'.format(
        args.seed,
        args.dataset,
        args.load,
        args.train_type)
    save_path = os.path.join(save_dir, save_name)
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(_jsonable(all_metrics), f, indent=2)

    print('saved beta sweep metrics to:', save_path)
    return all_metrics


def compare_init_seed_sensitivity(args, init_seed_list=(0, 1, 2, 3, 4), fixed_split_seed=42, fixed_training_seed=42):
    exp_args = copy.deepcopy(args)
    _normalize_runtime_args(exp_args)
    _set_all_seeds(int(fixed_split_seed))
    fixed_data_bundle = _prepare_data_bundle(exp_args)

    all_metrics = []
    for init_seed in init_seed_list:
        run_args = copy.deepcopy(args)
        run_args.seed = int(init_seed)
        metrics = DG(
            run_args,
            return_metrics=True,
            fixed_data_bundle=fixed_data_bundle,
            training_seed=int(fixed_training_seed),
            init_seed=int(init_seed),
        )
        all_metrics.append(metrics)

    print('\nInitialization sensitivity results:')
    print('seed\ttest_acc\ttest_macro_f1\ttest_macro_recall\ttest_minority_recall')
    for item in all_metrics:
        print('{}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}'.format(
            item['init_seed'],
            item['test_accuracy'],
            item['test_macro_f1'],
            item['test_macro_recall'],
            item['test_minority_class_recall'],
        ))

    save_dir = os.path.join(args.save_dir, 'result2')
    os.makedirs(save_dir, exist_ok=True)

    save_name = '{}-{}-{}-init-seed-sensitivity-{}.json'.format(
        args.train_type,
        args.dataset,
        args.load,
        '-'.join([str(s) for s in init_seed_list]))
    save_path = os.path.join(save_dir, save_name)
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(
            _jsonable(
            {
                'fixed_split_seed': int(fixed_split_seed),
                'fixed_training_seed': int(fixed_training_seed),
                'init_seeds': [int(s) for s in init_seed_list],
                'metrics': all_metrics,
            }),
            f,
            indent=2
        )

    print('saved initialization sensitivity metrics to:', save_path)
    return all_metrics


def compare_imf_metrics(
    args,
    imf_list=(5, 15, 25, 50),
    fixed_split_seed=42,
    fixed_training_seed=42,
    fixed_init_seed=42,
):
    all_metrics = []
    for imf in imf_list:
        run_args = copy.deepcopy(args)
        run_args.alpha = float(imf)
        run_args.seed = int(fixed_init_seed)

        exp_args = copy.deepcopy(run_args)
        _normalize_runtime_args(exp_args)
        _set_all_seeds(int(fixed_split_seed))
        fixed_data_bundle = _prepare_data_bundle(exp_args)

        metrics = DG(
            run_args,
            return_metrics=True,
            fixed_data_bundle=fixed_data_bundle,
            training_seed=int(fixed_training_seed),
            init_seed=int(fixed_init_seed),
        )
        if not isinstance(metrics, dict):
            raise TypeError('DG(return_metrics=True) must return a metrics dict.')
        metrics['imf'] = float(imf)
        all_metrics.append(metrics)

    print('\nIMF sweep results (four core metrics):')
    print('imf\ttest_acc\ttest_macro_f1\ttest_macro_recall\ttest_minority_recall')
    for item in all_metrics:
        print('{:.0f}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}'.format(
            item['imf'],
            item['test_accuracy'],
            item['test_macro_f1'],
            item['test_macro_recall'],
            item['test_minority_class_recall'],
        ))

    save_dir = os.path.join(args.save_dir, 'result2')
    os.makedirs(save_dir, exist_ok=True)

    save_name = '{}-{}-{}-imf-metrics-{}.json'.format(
        args.train_type,
        args.dataset,
        args.load,
        '-'.join([str(int(v)) for v in imf_list]),
    )
    save_path = os.path.join(save_dir, save_name)
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(
            _jsonable(
            {
                'fixed_split_seed': int(fixed_split_seed),
                'fixed_training_seed': int(fixed_training_seed),
                'fixed_init_seed': int(fixed_init_seed),
                'imf_list': [float(v) for v in imf_list],
                'metrics': all_metrics,
            }),
            f,
            indent=2,
        )

    print('saved IMF metrics to:', save_path)
    return all_metrics


def compare_num_feature_sensitivity(
    args,
    num_feature_list=(50, 100, 150),
    fixed_split_seed=42,
    fixed_training_seed=42,
    fixed_init_seed=42,
):
    exp_args = copy.deepcopy(args)
    _normalize_runtime_args(exp_args)
    _set_all_seeds(int(fixed_split_seed))
    fixed_data_bundle = _prepare_data_bundle(exp_args)

    all_metrics = []
    for num_feature in num_feature_list:
        run_args = copy.deepcopy(args)
        run_args.num_of_feature = int(num_feature)
        run_args.seed = int(fixed_init_seed)
        metrics = DG(
            run_args,
            return_metrics=True,
            fixed_data_bundle=fixed_data_bundle,
            training_seed=int(fixed_training_seed),
            init_seed=int(fixed_init_seed),
        )
        all_metrics.append(metrics)

    print('\nNum-of-feature sensitivity results:')
    print('num_feature\ttest_acc\ttest_macro_f1\ttest_macro_recall\ttest_minority_recall\tserver_time(s)')
    for item in all_metrics:
        print('{}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.2f}'.format(
            item['num_of_feature'],
            item['test_accuracy'],
            item['test_macro_f1'],
            item['test_macro_recall'],
            item['test_minority_class_recall'],
            item['server_training_time_sec']))

    save_dir = os.path.join(args.save_dir, 'result2')
    os.makedirs(save_dir, exist_ok=True)

    save_name = '{}-{}-{}-num-feature-sensitivity-{}.json'.format(
        args.train_type,
        args.dataset,
        args.load,
        '-'.join([str(n) for n in num_feature_list]))
    save_path = os.path.join(save_dir, save_name)
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(
            _jsonable(
            {
                'fixed_split_seed': int(fixed_split_seed),
                'fixed_training_seed': int(fixed_training_seed),
                'fixed_init_seed': int(fixed_init_seed),
                'num_feature_list': [int(n) for n in num_feature_list],
                'metrics': all_metrics,
            }),
            f,
            indent=2,
        )

    print('saved num-of-feature sensitivity metrics to:', save_path)
    return all_metrics


def compare_server_lr_sensitivity(
    args,
    server_lr_list=(0.01, 0.05, 0.1, 0.2),
    fixed_split_seed=42,
    fixed_training_seed=42,
    fixed_init_seed=42,
):
    exp_args = copy.deepcopy(args)
    _normalize_runtime_args(exp_args)
    _set_all_seeds(int(fixed_split_seed))
    fixed_data_bundle = _prepare_data_bundle(exp_args)

    all_metrics = []
    for server_lr in server_lr_list:
        run_args = copy.deepcopy(args)
        run_args.lr_net = float(server_lr)
        run_args.seed = int(fixed_init_seed)
        metrics = DG(
            run_args,
            return_metrics=True,
            fixed_data_bundle=fixed_data_bundle,
            training_seed=int(fixed_training_seed),
            init_seed=int(fixed_init_seed),
        )
        if not isinstance(metrics, dict):
            raise TypeError('DG(return_metrics=True) must return a metrics dict.')
        metrics['server_lr'] = float(server_lr)
        all_metrics.append(metrics)

    print('\nServer learning-rate sensitivity results:')
    print('server_lr\ttest_acc\ttest_macro_f1\ttest_macro_recall\ttest_minority_recall\tserver_time(s)')
    for item in all_metrics:
        print('{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.2f}'.format(
            item['server_lr'],
            item['test_accuracy'],
            item['test_macro_f1'],
            item['test_macro_recall'],
            item['test_minority_class_recall'],
            item['server_training_time_sec']))

    save_dir = os.path.join(args.save_dir, 'result2')
    os.makedirs(save_dir, exist_ok=True)

    lr_tag = '-'.join([('{:.3f}'.format(float(v))).rstrip('0').rstrip('.') for v in server_lr_list])
    save_name = '{}-{}-{}-server-lr-sensitivity-{}.json'.format(
        args.train_type,
        args.dataset,
        args.load,
        lr_tag)
    save_path = os.path.join(save_dir, save_name)
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(
            _jsonable(
            {
                'fixed_split_seed': int(fixed_split_seed),
                'fixed_training_seed': int(fixed_training_seed),
                'fixed_init_seed': int(fixed_init_seed),
                'server_lr_list': [float(v) for v in server_lr_list],
                'metrics': all_metrics,
            }),
            f,
            indent=2,
        )

    print('saved server-lr sensitivity metrics to:', save_path)
    return all_metrics


def compare_client_count_methods(
    args,
    client_list=(3, 6, 10, 20),
    method_list=('fedavg', 'fedprox', 'fedfocal', 'dg-fl'),
    fixed_split_seed=42,
    fixed_training_seed=42,
    fixed_init_seed=42,
):
    all_metrics = []

    for num_clients in client_list:
        exp_args = copy.deepcopy(args)
        exp_args.num_clients = int(num_clients)
        exp_args.seed = int(fixed_init_seed)
        _normalize_runtime_args(exp_args)

        _set_all_seeds(int(fixed_split_seed))
        fixed_data_bundle = _prepare_data_bundle(exp_args)

        for method in method_list:
            run_args = copy.deepcopy(exp_args)
            run_args.train_type = method
            metrics = DG(
                run_args,
                return_metrics=True,
                fixed_data_bundle=fixed_data_bundle,
                training_seed=int(fixed_training_seed),
                init_seed=int(fixed_init_seed),
            )
            if not isinstance(metrics, dict):
                raise TypeError('DG(return_metrics=True) must return a metrics dict.')
            metrics['num_clients'] = int(num_clients)
            all_metrics.append(metrics)

    print('\nClient-count and method comparison results:')
    print('clients\tmethod\ttest_acc\ttest_macro_f1\ttest_macro_recall\ttest_minority_recall\tserver_time(s)')
    for item in all_metrics:
        print('{}\t{}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.2f}'.format(
            item['num_clients'],
            item['train_type'],
            item['test_accuracy'],
            item['test_macro_f1'],
            item['test_macro_recall'],
            item['test_minority_class_recall'],
            item['server_training_time_sec']))

    save_dir = os.path.join(args.save_dir, 'result2')
    os.makedirs(save_dir, exist_ok=True)

    save_name = '{}-{}-{}-clients-methods-{}.json'.format(
        args.dataset,
        args.load,
        args.train_type,
        '-'.join([str(c) for c in client_list]))
    save_path = os.path.join(save_dir, save_name)
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(
            _jsonable(
            {
                'fixed_split_seed': int(fixed_split_seed),
                'fixed_training_seed': int(fixed_training_seed),
                'fixed_init_seed': int(fixed_init_seed),
                'client_list': [int(c) for c in client_list],
                'method_list': [str(m) for m in method_list],
                'metrics': all_metrics,
            }),
            f,
            indent=2,
        )

    print('saved clients-methods comparison metrics to:', save_path)
    return all_metrics


def compare_alpha_sensitivity(
    args,
    alpha_list=(5, 15, 25, 50),
    fixed_split_seed=42,
    fixed_training_seed=42,
    fixed_init_seed=42,
):
    return compare_imf_metrics(
        args,
        imf_list=alpha_list,
        fixed_split_seed=fixed_split_seed,
        fixed_training_seed=fixed_training_seed,
        fixed_init_seed=fixed_init_seed,
    )


def compare_loss_alpha_sensitivity(
    args,
    loss_alpha_list=(0.1, 0.3, 0.5, 0.7, 0.9),
    fixed_split_seed=42,
    fixed_training_seed=42,
    fixed_init_seed=42,
):
    exp_args = copy.deepcopy(args)
    exp_args.train_type = 'dg-fl'
    _normalize_runtime_args(exp_args)
    _set_all_seeds(int(fixed_split_seed))
    fixed_data_bundle = _prepare_data_bundle(exp_args)

    all_metrics = []
    for loss_alpha in loss_alpha_list:
        run_args = copy.deepcopy(args)
        run_args.train_type = 'dg-fl'
        run_args.loss_alpha = float(loss_alpha)
        run_args.seed = int(fixed_init_seed)
        metrics = DG(
            run_args,
            return_metrics=True,
            fixed_data_bundle=fixed_data_bundle,
            training_seed=int(fixed_training_seed),
            init_seed=int(fixed_init_seed),
        )
        metrics['loss_alpha'] = float(loss_alpha)
        metrics['ablation'] = 'loss-alpha-{}'.format(loss_alpha)
        all_metrics.append(metrics)

    print('\nDual-loss alpha sensitivity results:')
    print('loss_alpha\ttest_acc\ttest_macro_f1\ttest_macro_recall\ttest_minority_recall\tserver_time(s)')
    for item in all_metrics:
        print('{:.1f}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.2f}'.format(
            item['loss_alpha'],
            item['test_accuracy'],
            item['test_macro_f1'],
            item['test_macro_recall'],
            item['test_minority_class_recall'],
            item['server_training_time_sec']))

    save_dir = os.path.join(args.save_dir, 'result2')
    os.makedirs(save_dir, exist_ok=True)
    save_name = '{}-{}-loss-alpha-sensitivity-{}.json'.format(
        args.dataset,
        args.load,
        '-'.join([str(v).replace('.', 'p') for v in loss_alpha_list]),
    )
    save_path = os.path.join(save_dir, save_name)
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(
            _jsonable({
                'fixed_split_seed': int(fixed_split_seed),
                'fixed_training_seed': int(fixed_training_seed),
                'fixed_init_seed': int(fixed_init_seed),
                'loss_alpha_list': [float(v) for v in loss_alpha_list],
                'metrics': all_metrics,
            }),
            f,
            indent=2,
        )

    print('saved dual-loss alpha sensitivity metrics to:', save_path)
    return all_metrics


def compare_ablation_components(
    args,
    method_list=('fedavg', 'dg-fl-no-gm', 'dg-fl-no-crt', 'dg-fl'),
    fixed_split_seed=42,
    fixed_training_seed=42,
    fixed_init_seed=42,
):
    exp_args = copy.deepcopy(args)
    _normalize_runtime_args(exp_args)
    _set_all_seeds(int(fixed_split_seed))
    fixed_data_bundle = _prepare_data_bundle(exp_args)

    all_metrics = []
    for method in method_list:
        run_args = copy.deepcopy(args)
        run_args.train_type = str(method)
        run_args.seed = int(fixed_init_seed)
        metrics = DG(
            run_args,
            return_metrics=True,
            fixed_data_bundle=fixed_data_bundle,
            training_seed=int(fixed_training_seed),
            init_seed=int(fixed_init_seed),
        )
        metrics['ablation'] = str(method)
        all_metrics.append(metrics)

    print('\nAblation results:')
    print('method\ttest_acc\ttest_macro_f1\ttest_macro_recall\ttest_minority_recall\tserver_time(s)')
    for item in all_metrics:
        print('{}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.2f}'.format(
            item['ablation'],
            item['test_accuracy'],
            item['test_macro_f1'],
            item['test_macro_recall'],
            item['test_minority_class_recall'],
            item['server_training_time_sec']))

    save_dir = os.path.join(args.save_dir, 'result2')
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, '{}-{}-ablation-components.json'.format(args.dataset, args.load))
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(
            _jsonable({
                'fixed_split_seed': int(fixed_split_seed),
                'fixed_training_seed': int(fixed_training_seed),
                'fixed_init_seed': int(fixed_init_seed),
                'method_list': [str(m) for m in method_list],
                'metrics': all_metrics,
            }),
            f,
            indent=2,
        )

    print('saved ablation metrics to:', save_path)
    return all_metrics


def compare_robustness(
    args,
    scenario_list=None,
    method_list=('fedavg', 'fedprox', 'fedfocal', 'dg-fl'),
    fixed_split_seed=42,
    fixed_training_seed=42,
    fixed_init_seed=42,
):
    if scenario_list is None:
        scenario_list = [
            {'name': 'clean'},
            {'name': 'label-noise-10pct', 'label_noise_rate': 0.10},
            {'name': 'feature-noise-0.05', 'feature_noise_std': 0.05},
            {'name': 'adversarial-25pct', 'adversarial_ratio': 0.25, 'adversarial_attack': 'sign_flip', 'adversarial_scale': 5.0},
            {'name': 'partial-participation-50pct', 'client_fraction': 0.50},
            {'name': 'device-epoch-jitter-50pct', 'local_epoch_jitter': 0.50},
        ]

    all_metrics = []
    for scenario in scenario_list:
        exp_args = copy.deepcopy(args)
        for key, value in scenario.items():
            if key != 'name':
                setattr(exp_args, key, value)
        exp_args.seed = int(fixed_init_seed)
        _normalize_runtime_args(exp_args)
        _set_all_seeds(int(fixed_split_seed))
        fixed_data_bundle = _prepare_data_bundle(exp_args)

        for method in method_list:
            run_args = copy.deepcopy(exp_args)
            run_args.train_type = str(method)
            metrics = DG(
                run_args,
                return_metrics=True,
                fixed_data_bundle=fixed_data_bundle,
                training_seed=int(fixed_training_seed),
                init_seed=int(fixed_init_seed),
            )
            metrics['robustness_scenario'] = str(scenario['name'])
            all_metrics.append(metrics)

    print('\nRobustness results:')
    print('scenario\tmethod\ttest_acc\ttest_macro_f1\ttest_macro_recall\ttest_minority_recall')
    for item in all_metrics:
        print('{}\t{}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}'.format(
            item['robustness_scenario'],
            item['train_type'],
            item['test_accuracy'],
            item['test_macro_f1'],
            item['test_macro_recall'],
            item['test_minority_class_recall']))

    save_dir = os.path.join(args.save_dir, 'result2')
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, '{}-{}-robustness.json'.format(args.dataset, args.load))
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(
            _jsonable({
                'fixed_split_seed': int(fixed_split_seed),
                'fixed_training_seed': int(fixed_training_seed),
                'fixed_init_seed': int(fixed_init_seed),
                'scenario_list': scenario_list,
                'method_list': [str(m) for m in method_list],
                'metrics': all_metrics,
            }),
            f,
            indent=2,
        )

    print('saved robustness metrics to:', save_path)
    return all_metrics


def compare_methods_repeated_seeds(
    args,
    seed_list=(1, 2, 3, 4, 5),
    method_list=('fedavg', 'fedprox', 'fedfocal', 'dg-fl'),
    metric_name='test_macro_f1',
):
    all_metrics = []
    for seed in seed_list:
        exp_args = copy.deepcopy(args)
        exp_args.seed = int(seed)
        _normalize_runtime_args(exp_args)
        _set_all_seeds(int(seed))
        fixed_data_bundle = _prepare_data_bundle(exp_args)

        for method in method_list:
            run_args = copy.deepcopy(exp_args)
            run_args.train_type = str(method)
            metrics = DG(
                run_args,
                return_metrics=True,
                fixed_data_bundle=fixed_data_bundle,
                training_seed=int(seed),
                init_seed=int(seed),
            )
            all_metrics.append(metrics)

    grouped = {}
    for method in method_list:
        values = [float(m[metric_name]) for m in all_metrics if m['train_type'] == method]
        grouped[str(method)] = {
            'mean': float(np.mean(values)),
            'std': float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            'values': values,
        }

    significance = {}
    if 'dg-fl' in grouped:
        dg_values = grouped['dg-fl']['values']
        for method in method_list:
            if method == 'dg-fl':
                continue
            significance['dg-fl_vs_{}'.format(method)] = _paired_ttest(dg_values, grouped[str(method)]['values'])

    save_dir = os.path.join(args.save_dir, 'result2')
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, '{}-{}-repeated-seeds-{}.json'.format(args.dataset, args.load, metric_name))
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(
            _jsonable({
                'seed_list': [int(s) for s in seed_list],
                'method_list': [str(m) for m in method_list],
                'metric_name': str(metric_name),
                'summary': grouped,
                'paired_t_tests': significance,
                'metrics': all_metrics,
            }),
            f,
            indent=2,
        )

    print('\nRepeated-seed summary for {}:'.format(metric_name))
    for method, item in grouped.items():
        print('{}\tmean={:.4f}\tstd={:.4f}'.format(method, item['mean'], item['std']))
    print('saved repeated-seed metrics to:', save_path)
    return {'summary': grouped, 'paired_t_tests': significance, 'metrics': all_metrics}


if __name__ == '__main__':
    seed = 42
    _set_all_seeds(seed)
    torch.backends.cudnn.deterministic = True  # cudnn
    args = args_parser()
    args.seed = seed
    args.dataset = 'mfpt'
    args.load = '150lbs'
    args.num_classes = 3
    args.num_clients = 3
    args.train_type = 'fedavg' # fedavg, fedprox, fedfocal, dg-fl
    compare_client_count_methods(
        args,
        client_list=(3, 6, 10, 20),
        method_list=('fedavg', 'fedprox', 'fedfocal', 'dg-fl'),
        fixed_split_seed=42,
        fixed_training_seed=42,
    )
