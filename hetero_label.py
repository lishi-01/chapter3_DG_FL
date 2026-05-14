# -*- encoding: utf-8 -*-
'''
@File    :   hetero_label.py
@Time    :   2023/02/28 10:52:58
@Author  :   Vansen 
'''

"""
    异构标签空间————>面向个性化学习任务——>验证和测试数据均与本地训练数据匹配
    BF-FL————面向全局模型任务——>统一的全局模型测试
"""
import copy
import random
import os, sys 
import logging

# 添加路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
from torch.optim import SGD
from torch.utils.data.dataloader import DataLoader

from chapter3_DG_FL.dg import DG
from tqdm import tqdm
from options import args_parser

from model.sit import SiT
from utils.split_data_for_hetero_label import split_data_hetero
from utils.dataset import dict2dataset, MyDataset


class Global:
    def __init__(self, args):
        self.device = args.device
        self.global_model = SiT(sig_size=1024, patch_size=16, embed_dim=128, num_heads=1, mlp_dim=128,num_classes=args.num_classes, k_blocks=1).cuda(args.device)
        
    def fedavg_asl(self, list_dicts_local_param, list_nums_lcoal_data):
        fedavg_global_params = copy.deepcopy(self.global_model.state_dict())
        total_num_local_data = sum(list_nums_lcoal_data)
        for name_params in list_dicts_local_param[0]:
            if not 'classifier' in name_params:
                list_values_param = []
                for dict_local_params, num_local_data in zip(list_dicts_local_param, list_nums_lcoal_data):
                    list_values_param.append(dict_local_params[name_params] * (num_local_data / total_num_local_data))
                value_global_param = sum(list_values_param)
                fedavg_global_params[name_params] = value_global_param
        self.global_model.load_state_dict(copy.deepcopy(fedavg_global_params))
    
    def fedavg(self, list_dicts_local_param, list_nums_lcoal_data):
        fedavg_global_params = copy.deepcopy(self.global_model.state_dict())
        total_num_local_data = sum(list_nums_lcoal_data)
        for name_params in list_dicts_local_param[0]:
            list_values_param = []
            for dict_local_params, num_local_data in zip(list_dicts_local_param, list_nums_lcoal_data):
                list_values_param.append(dict_local_params[name_params] * (num_local_data / total_num_local_data))
            value_global_param = sum(list_values_param)
            fedavg_global_params[name_params] = value_global_param
        self.global_model.load_state_dict(copy.deepcopy(fedavg_global_params))
    
    def global_eval(self, args, fedavg_params, data_test):
        self.global_model.load_state_dict(fedavg_params)
        self.global_model.eval()
        num_corrects = 0           
        test_loader = DataLoader(data_test, batch_size=64)
        for _, (sigs, labels) in enumerate(test_loader):
            sigs = sigs.cuda(args.device)
            outputs = self.global_model(sigs)
            predicts = torch.max(outputs, 1)[1]
            num_corrects += sum(torch.eq(predicts.cpu(), labels))
        accuracy = num_corrects / len(data_test)
        return accuracy
    
    def download_params(self):
        weight = {}
        for k, v in self.global_model.named_parameters():
            if "classifier" in k:
                continue
            else:
                weight[k] = v.clone()
        return weight

class Local:
    def __init__(self, data_client, args):
        self.data_client = data_client
        self.device = args.device
        self.criterion = nn.CrossEntropyLoss().to(args.device)
        self.local_model = SiT(sig_size=1024, patch_size=16, embed_dim=128, num_heads=1, mlp_dim=128,num_classes=args.num_classes, k_blocks=1).cuda(args.device)
        self.optimizer = SGD(self.local_model.parameters(), lr=args.lr_local_training)

    def local_train(self, args):
        self.local_model.train()
        data_loader = DataLoader(dataset=self.data_client['train'], batch_size=args.batch_size_local_training, shuffle=True, num_workers=4)  
        for _ in range(args.num_epochs_local_training):       
            for _, (sigs, labels) in enumerate(data_loader):
                sigs, labels = sigs.cuda(args.device), labels.cuda(args.device)
                outputs = self.local_model(sigs)
                loss = self.criterion(outputs, labels)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()                 
        return self.local_model.state_dict()
    
    def local_test(self, args):
        with torch.no_grad():
            self.local_model.eval()
            if args.test:
                loader = DataLoader(self.data_client['test'], batch_size=64, drop_last=False)    
                total_num = len(self.data_client['test'])            
            else:
                loader = DataLoader(self.data_client['valid'], batch_size=64, drop_last=False)
                total_num = len(self.data_client['valid'])   

            corrects = 0
            for _, (sigs, labels) in enumerate(loader):
                sigs = sigs.to(self.device)
                outputs = self.local_model(sigs)
                preds = torch.max(outputs, 1)[1]
                corrects += sum(torch.eq(preds.cpu(), labels)).item()
            accuracy = corrects / total_num
        return accuracy

    def local_reload(self, global_params):
        for k, v in self.local_model.named_parameters():
            if 'classifier' in k:
                break
            v.data = global_params[k]


def ASL_FL(args):
    print('dataset\n'
        'train_type:{tt}, load:{load}\n'
        'hetero:{hetero}, num_classes:{num_class}, num_clients:{num_client}\n'.format(dataset=args.dataset,
            tt=args.train_type,
            load=args.load,
            hetero=args.hetero, num_class=args.num_classes, num_client=args.num_clients))
    if args.dataset == 'mfpt':
        args.data_path = '/home/Yang.ws/HHD/FedL/dataset_thesis/mfpt_rate_0.6_chapter3.npy'

    data = np.load(args.data_path, allow_pickle=True).item()
    train_clients, valid_data, test_data = split_data_hetero(args, data)  
    global_model = Global(args=args)    
    
    # init clients 
    local_models = [None for _ in range(args.num_clients)]
    for i in range(args.num_clients):
        labels_len = len(train_clients[i])
        args.num_classes = labels_len
        train_data = dict2dataset(train_clients[i])
        train_data = MyDataset(train_data)
        # valid dataset
        val_data = dict2dataset(valid_data[i])
        val_data = MyDataset(val_data)
        logging.info("length of valid dataset:{}".format(len(valid_data)))
        # test dataset
        tes_data = dict2dataset(test_data[i])
        tes_data = MyDataset(tes_data)
        logging.info("length of test dataset:{}".format(len(test_data)))
        data_client = {
            'train':train_data, 'valid':val_data, 'test':tes_data
        } 
        local_models[i] = Local(data_client=data_client, args=args)

    # train process
    list_local_params = [None for _ in range(args.num_clients)]
    list_nums_local_data = [0 for _ in range(args.num_clients)]
    test_params = [None for _ in range(args.num_clients)]
    valid_acc = [0 for _ in range(args.num_clients)]
    test_acc = [0 for _ in range(args.num_clients)]
    
    for r in tqdm(range(1, args.num_rounds+1), desc='Training'):
        global_params = global_model.download_params()
        for client in range(args.num_clients):
            # local update
            local_models[client].local_reload(global_params)
            local_params = local_models[client].local_train(args)
            list_local_params[client]= local_params
            list_nums_local_data[client] = len(train_clients[client])

        # aggreagting local models with fedavg
        global_model.fedavg_asl(list_local_params, list_nums_local_data)
        feature_params = global_model.download_params()

        # global eval
        for c in range(args.num_clients):
            local_models[c].local_reload(feature_params)
            args.test = False
            train_acc = local_models[c].local_test(args)
            if train_acc >= valid_acc[c]:
                valid_acc[c] = train_acc
                test_params[c] = copy.deepcopy(local_models[c].local_model.state_dict())    
        info = ('Epoch:{}, train number:{}, seed:{}, valid acc: {:.2f}%'.format(r, args.train_number, args.seed, 100 * np.mean(valid_acc)))
        tqdm.write(info)

    # global test
    for c in range(args.num_clients):
        local_models[c].local_model.load_state_dict(test_params[c])
        args.test = True
        test_acc[c] = local_models[c].local_test(args)
    print("test acc:", test_acc)
    
    save_model = {}
    save_model_name = str(args.seed) + args.dataset + '-' +  args.load + '-' + '{}.pth'.format(args.train_type)
    # save_acc_name = args.seed + args.dataset + '-' +  args.load + '-' + '{}.npy'.format(args.train_type)    
    
    weight_save_path = os.path.join(args.save_dir, 'hetero_checkpoint', save_model_name)
    # acc_save_path = os.path.join(args.save_dir, 'hetero_result', save_acc_name)
    for i, param in enumerate(test_params):
        save_model[i] = param

    torch.save(test_params, weight_save_path)
    # np.save(acc_save_path, test_acc)
    return test_acc

if __name__ == '__main__':
    random.seed(7)
    seed_list = [random.randint(1,1000) for _ in range(5)]
    test_acc = []
    for seed in seed_list:
        torch.manual_seed(seed)  # cpu
        torch.cuda.manual_seed(seed)  # gpu
        np.random.seed(seed)  # numpy
        random.seed(seed)  # random and transforms
        torch.backends.cudnn.deterministic = True  # cudnn
        args = args_parser()
        args.seed = seed
        args.train_type = 'bf'
        # if args.dataset == 'mfpt':
        #     args.data_path = '/home/Yang.ws/HHD/FedL/dataset_thesis/mfpt_rate_0.6_chapter3.npy'
        if args.train_type == 'asl':
            dataset = np.load(args.data_path, allow_pickle=True).item()
            acc = ASL_FL(args)
        else:
            acc = DG(args)
        test_acc.append(acc)

