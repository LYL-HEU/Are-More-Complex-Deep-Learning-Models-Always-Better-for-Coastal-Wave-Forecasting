import torch
import numpy as np
from model import PatchTST, ARModel, TCN, TimeSeriesTransformer, TimeSeriesANN
from datetime import datetime, timedelta
import xarray as xr
import time
import pandas as pd

start_date = datetime(2023, 10, 1).strftime("%Y-%m-%d")
end_date = datetime(2023, 12, 31).strftime("%Y-%m-%d")
Time = slice(start_date, end_date)
t = 2

def read_split_data():
    file_path = '42001_24_2.txt'
    # 读取数据到 NumPy 数组
    data = np.loadtxt(file_path)
    hs = data[:, [0, 1, 2, 3, 4, 8]]
    hs = hs[hs[:, 5] < 50]
    hs[:, 4] = hs[:, 4] - 10
    data = pd.DataFrame(hs, columns=['Year', 'Month', 'Day', 'Hour', 'Minute', 'WaveHeight'])

    # 将时间列组合为一个datetime对象
    data['Datetime'] = pd.to_datetime(data[['Year', 'Month', 'Day', 'Hour', 'Minute']])

    # 设置时间为索引
    data.set_index('Datetime', inplace=True)

    # 生成完整的时间范围
    full_time_range = pd.date_range(start=data.index.min(), end=data.index.max(), freq='30T')

    # 重新索引以找到缺失的数据
    data = data.reindex(full_time_range)

    # 用前一个数据点的值填充缺失值
    data['WaveHeight'].fillna(method='ffill', inplace=True)
    hs = data.values
    hs = hs[::2, 5]
    data = xr.open_dataset('hs_23.nc')
    hs = data.sel(time=Time)['swh']
    hs = hs[:, 6, 9]
    def prepare_data(series, input_size=2, output_size=2):
        X, y = [], []
        for i in range(len(series) - input_size - output_size):
            X.append(series[i:i + input_size])
            y.append(series[i + input_size + output_size])
        return torch.tensor(np.array(X)).float(), torch.tensor(np.array(y)).float()

    in_data, out_data = prepare_data(hs, t, t)

    return in_data, out_data


def mae(actual, predicted):
    mask = ~torch.isnan(actual)
    return torch.mean(torch.abs(actual[mask] - predicted[mask]))


def pearson_correlation(x, y):
    # 转换为 numpy 数组
    x = np.array(x)
    y = np.array(y)

    # 计算平均值
    mean_x = np.mean(x)
    mean_y = np.mean(y)

    # 计算分子
    numerator = np.sum((x - mean_x) * (y - mean_y))

    # 计算分母
    denominator = np.sqrt(np.sum((x - mean_x) ** 2) * np.sum((y - mean_y) ** 2))

    # 计算皮尔逊相关系数
    if denominator == 0:
        return 0
    else:
        return numerator / denominator


import torch.nn.functional as F


def predict(weight_path):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # create model
    loss_function = torch.nn.L1Loss()

    # input_dim = 1  # Number of features in input
    # hidden_dim = 64
    # num_layers = 4
    # num_heads = 8
    # patch_size = 4
    # forecast_horizon = 1

    # Instantiate model
    # model = PatchTST(input_dim, hidden_dim, num_layers, num_heads, patch_size, forecast_horizon).to(device)
    # model = ARModel(12).to(device)
    input_size = 1  # 输入特征数量
    output_size = 1  # 预测的时刻数
    num_channels = [64, 128, 256]  # TCN 层的输出通道数
    kernel_size = 3

    # 初始化模型
    model = TCN(input_size, output_size, num_channels, kernel_size).to(device)
    # input_dim = 1  # 输入特征维度（例如一个时间序列数据的单个值）
    # model_dim = 64  # Transformer 模型的维度
    # num_heads = 4  # 多头注意力机制的头数
    # num_layers = 3  # 编码器和解码器层数
    # output_dim = 1  # 输出特征维度（例如一个时间序列数据的单个预测值）
    # input_length = 12  # 输入序列的长度
    # output_length = 1  # 目标序列的长度
    #
    # model = TimeSeriesTransformer(input_dim, model_dim, num_heads, num_layers, output_dim, input_length,
    #                               output_length).to(device)
    model = TimeSeriesANN(input_size=t).to(device)
    accu_loss = torch.zeros(1).to(device)
    # load model weights
    model.load_state_dict(torch.load(weight_path, map_location=device))

    data_input, data_out = read_split_data()
    predict_data = []
    with torch.no_grad():
        for i in range(data_input.shape[0]):
            in_data = data_input[i].unsqueeze(0)
            out_data = data_out[i].unsqueeze(0)
            predict = model(in_data.to(device)).squeeze(0)
            predict_data.append(predict.cpu())
            loss = loss_function(predict.to(device), out_data.to(device))
            accu_loss += loss
            # if i % 10 == 0 or i == data_input.shape[0]:
            #     print("loss: {:.4f}".format(accu_loss.item() / (i + 1)))
        print(accu_loss/data_input.shape[0])
    return np.concatenate(predict_data, axis=0), np.array(data_out.cpu())


if __name__ == '__main__':
    weight_path = r"./weights1/model-best-ANN-" + str(int(t)) + ".pt"
    predict, real = predict(weight_path)
    np.save('pre_ANN-' + str(int(t)), predict)
    np.save('real-' + str(int(t)), real)
    import matplotlib.pyplot as plt

    # 示例数据
    x = np.arange(1, len(predict)+1)
    fig, axs = plt.subplots(2, 1, figsize=(10, 8))
    # 绘制折线图
    # 绘制折线图
    axs[0].plot(x[t:], predict[t:], label='1', )  # 使用标记'o'标识数据点
    axs[0].plot(x[t:], real[t:], label='2')  # 使用标记'x'标识数据点
    axs[1].plot(x[t:], predict[t:] - real[:-t], label='predict', )  # 使用标记'o'标识数据点
    axs[1].plot(x[t:], real[t:] - real[:-t], label='real')  # 使用标记'x'标识数据点

    # 显示图例
    plt.legend()

    # 显示图形
    plt.show()
    r1 = pearson_correlation(predict[t:]-real[:-t], real[t:]-real[:-t])
    r2 = pearson_correlation(predict[t:], real[t:])
    print(r1, r2)

