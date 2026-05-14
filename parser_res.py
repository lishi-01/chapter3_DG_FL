import os
import numpy as np
import matplotlib.pyplot as plt


def draw_acc(mean, std, imf):

    plt.rcParams['font.size'] = 10
    plt.rcParams['font.family'] = "Times New Roman"

    total_width = 0.8
    n = 4
    width = total_width / n
    xaxis = np.arange(4)
    error_params = dict(elinewidth=2, ecolor='k', capsize=3)

    colors = ['#F5011F', '#AC0BDE', '#D69901', '#008000']
    x1, x2, x3, x4 = mean.values() # y-axis value # mean acc 
    y1, y2, y3, y4 = std.values() # error bar: std acc

    x1, x2, x3, x4 = list(x1.values()), list(x2.values()), list(x3.values()), list(x4.values())
    y1, y2, y3, y4 = list(y1.values()), list(y2.values()), list(y3.values()), list(y4.values())

    ticks = imf
    plt.figure(figsize=(4,3))
    plt.ylim((0,100))
    plt.bar(xaxis- 2 * width, x1, width=width, yerr=y1, color=colors[0], error_kw=error_params, label='FedAvg')
    plt.bar(xaxis- width, x2, width=width, color=colors[1], yerr=y2, error_kw=error_params, label='FedProx')
    plt.bar(xaxis, x3, width=width, color=colors[2], yerr=y3, error_kw=error_params, label='FedFocal')
    plt.bar(xaxis+width, x4,width=width, color=colors[3], yerr=y4, error_kw=error_params, label='BG-FL')
    
    plt.xticks(np.arange(4)-width/2, ticks)
    plt.yticks(fontproperties="SimSun")
    plt.ylabel("测试准确率(%)", fontproperties="SimSun")
    
    plt.legend(loc='lower left')
    plt.title("场景2", fontproperties="SimSun")
    # plt.xlabel("不平衡因子取值", fontproperties="SimSun")
    plt.xlabel("比例因子取值", fontproperties="SimSun")
    plt.tight_layout()
    plt.savefig("D:/GYP file/论文/论文/06.学位论文代码/06.学位论文代码/chapter3_DG_FL/fig1/{}.jpg".format(dataset_name), dpi=300)


train_type = ['fedavg', 'fedprox', 'fedfocal', 'dg']
res_dir = "D:/GYP file/论文/论文/06.学位论文代码/06.学位论文代码/chapter3_DG_FL/result2"
imf = [5, 15, 25, 50]
dataset_name = 'mfpt-150lbs'

acc_mean = {}
acc_std = {}
for t in train_type:
    acc_mean[t] = {}
    acc_std[t] = {}
    for i in imf:
        acc_mean[t][i] = None
        acc_std[t][i] = None

for file in os.listdir(res_dir):
    if not dataset_name in file:
        continue
    if not os.path.isfile(os.path.join(res_dir, file)):
        continue
    if 'dg-fl' in file:
        _, _, imfa, meth = file[:-7].split('-')
    else:
        _, _, imfa, meth = file[:-4].split('-')

    data = np.load(os.path.join(res_dir, file), allow_pickle=True)
    acc_std[meth][float(imfa)] = round(np.std(data) * 20, 2)   
    acc_mean[meth][float(imfa)] = round(np.mean(data) * 100, 2)

draw_acc(acc_mean, acc_std, imf)
print('end!')
