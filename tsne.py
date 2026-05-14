import torch
from torch.utils.data import DataLoader
from sklearn.manifold import TSNE

import matplotlib.pyplot as plt
import numpy as np
import random
import sys
sys.path.append("/home/Yang.ws/HHD/FedL/")


from options import args_parser
from model.san import SAN
from utils.dataset import dict2dataset, MyDataset
from utils.split_data import split_data

def plot_embedding(data, label, title):
    for i in range(len(data)):
        x_min, x_max = np.min(data[i], 0), np.max(data[i], 0)
        data[i] = (data[i] - x_min) / (x_max - x_min)

    plt.figure(figsize=(6,6))
    plt.rcParams['font.family'] = "Times New Roman"
    plt.rcParams["font.size"] = 16
    
    label_size = 8.
    color_size = 9
        
    ax1 = plt.subplot(221)
    for i in range(data[0].shape[0]):
        ax1.text(data[0][i, 0], data[0][i, 1], str(label[0][i]),
                 color=plt.cm.Set1(label[0][i] / label_size),
                 fontdict={'weight': 'bold', 'size':color_size})
    ax1.set_title(title[0])
    ax1.set_xlabel("维度1", fontproperties="SimSun", fontsize=16)
    ax1.set_ylabel("维度2", fontproperties="SimSun", fontsize=16)
    
    ax2 = plt.subplot(222)
    for i in range(data[1].shape[0]):
        ax2.text(data[1][i, 0], data[1][i, 1], str(label[1][i]),
                 color=plt.cm.Set1(label[1][i] / label_size),
                 fontdict={'weight': 'bold', 'size':color_size})
    ax2.set_title(title[1])    
    ax2.set_xlabel("维度1", fontproperties="SimSun", fontsize=16)
    ax2.set_ylabel("维度2", fontproperties="SimSun", fontsize=16)
       
    ax3 = plt.subplot(223)
    for i in range(data[2].shape[0]):
        ax3.text(data[2][i, 0], data[2][i, 1], str(label[2][i]),
                 color=plt.cm.Set1(label[2][i] / label_size),
                 fontdict={'weight': 'bold', 'size': color_size})
    ax3.set_title(title[2])  
    ax3.set_xlabel("维度1", fontproperties="SimSun", fontsize=16)
    ax3.set_ylabel("维度2", fontproperties="SimSun", fontsize=16)
       
    ax4 = plt.subplot(224)
    for i in range(data[3].shape[0]):
        ax4.text(data[3][i, 0], data[3][i, 1], str(label[3][i]),
                 color=plt.cm.Set1(label[3][i] / label_size),
                 fontdict={'weight': 'bold', 'size': color_size})
    ax4.set_title(title[3])  
    ax4.set_xlabel("维度1", fontproperties="SimSun", fontsize=16)
    ax4.set_ylabel("维度2", fontproperties="SimSun", fontsize=16)
    plt.tight_layout()
    plt.savefig("/home/Yang.ws/HHD/FedL/chapter3_DG_FL/fig/t-sne-{}-{}-{}.png".format(args.load, args.tail, num), dpi=300)

random.seed(7)
device = torch.device("cuda")
args = args_parser()
args.dataset = 'foxconn'
# args.load = '150lbs'
args.num_classes = 4
args.load = 'unload'
args.cond = '6000rpm'
args.num_clients = 1
args.test_number = 100
args.tail = 'exp'

# model test
# data_path = "/home/Yang.ws/HHD/FedL/dataset_thesis/mfpt_rate_0.6_chapter3.npy"
data_path = "/home/Yang.ws/HHD/FedL/dataset_thesis/foxconn_chapter2.npy"

datasets = np.load(data_path, allow_pickle=True).item()
methods = ['FedAvg', 'FedProx', "FedFocal", "BG-FL"]
num = 15
seed = 332
fedavg_path = "/home/Yang.ws/HHD/FedL/chapter3_DG_FL/checkpoint2/{}-{}-{}-{}-{}.0-fedavg.pth".format(seed, args.dataset, args.load, args.tail, num)
fedprox_path = "/home/Yang.ws/HHD/FedL/chapter3_DG_FL/checkpoint2/{}-{}-{}-{}-{}.0-fedprox.pth".format(seed, args.dataset, args.load, args.tail, num)
fedfocal_path = "/home/Yang.ws/HHD/FedL/chapter3_DG_FL/checkpoint2/{}-{}-{}-{}-{}.0-fedfocal.pth".format(seed, args.dataset, args.load, args.tail, num)
dg_path = "/home/Yang.ws/HHD/FedL/chapter3_DG_FL/checkpoint2/{}-{}-{}-{}-{}.0-dg-fl.pth".format(seed, args.dataset, args.load, args.tail, num)
mtd_path = [fedavg_path, fedprox_path, fedfocal_path, dg_path]
sit_model = SAN(sig_size=1024, patch_size=16, embed_dim=128, num_heads=1, mlp_dim=128, num_classes=args.num_classes, k_blocks=1).to(device)

with torch.no_grad():
    _, _, data_test = split_data(args, datasets)
    data_test = dict2dataset(data_test)
    data_test = MyDataset(data_test)
    data_loader = DataLoader(data_test, batch_size=100, shuffle=True, drop_last=False)
    features = []
    labels = []
    preds = []
    for i, p in enumerate(mtd_path):
        sit_model.load_state_dict(torch.load(p))
        label = []
        pred = []
        feature = []
        correct = 0
        for data, lbl in data_loader:
            label.extend(lbl.numpy())
            data = data.to(device)
            ft, output = sit_model(data)
            output = torch.max(output, -1)[1].cpu().numpy()
            correct += sum(output == lbl.numpy())
            feature.extend(ft.cpu().numpy())
            pred.extend(output)
        features.append(feature)
        preds.append(pred)
        labels.append(label)
        print(methods[i], round(100 * correct / (args.test_number * args.num_classes), 2))

# t-SNE可视化
feature_data = [np.array(feature) for feature in features]
labels = np.array(labels)

features_data = []
tsne = TSNE(n_components=2, init='pca')
for fea in feature_data:
    res = tsne.fit_transform(fea)
    features_data.append(res)
plot_embedding(features_data, labels, title=methods)
print('t-SNE, end!')

# # 混淆矩阵
# labels_anno = ['N', 'IF', 'OF', 'CF']
# def plot_confusion_matrix(cm, methods, i):
#     plt.rcParams["font.family"] = "Times New Roman"
#     plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Greens)
#     plt.title(methods[i])
#     plt.colorbar()
#     xlocations = np.array(range(len(labels)))
#     plt.xticks(xlocations, labels_anno, rotation=0)
#     plt.yticks(xlocations, labels_anno)
#     plt.ylabel('真实类别', fontproperties="SimSun")
#     plt.xlabel('预测类别', fontproperties="SimSun")
#     plt.tight_layout()
#     plt.savefig("/home/Yang.ws/HHD/FedL/chapter3_DG_FL/fig/cm{}-{}.jpg".format(methods[i], num), dpi=300)

# for i in range(4):
#     y_true = labels[i]
#     y_pred = preds[i]
#     tick_marks = np.array(range(len(labels_anno))) + 0.5
#     cm = confusion_matrix(y_true, y_pred)
#     np.set_printoptions(precision=2)
#     cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
#     plt.figure(figsize=(5, 5), dpi=300)

#     ind_array = np.arange(len(labels))
#     x, y = np.meshgrid(ind_array, ind_array)

#     for x_val, y_val in zip(x.flatten(), y.flatten()):
#         c = cm_normalized[y_val][x_val]
#         plt.text(x_val, y_val, "%0.2f" % (c,), color='black', fontsize=10,  va='center', ha='center')

#     plt.gca().set_xticks(tick_marks, minor=True)
#     plt.gca().set_yticks(tick_marks, minor=True)
#     plt.gcf().subplots_adjust(bottom=0.15)
#     plot_confusion_matrix(cm_normalized, methods, i)

# print("confusion matrix end!")
