import numpy as np
import torch
from torch import nn
from tqdm import tqdm
import sys
import pandas as pd
from datetime import datetime
import os
import xarray as xr
t_in = 24
t_out = 24


def prepare_data(series, input_size=6, output_size=6, step=8):
    X, y = [], []
    for i in range(0, len(series) - input_size - output_size, step):
        X.append(series[i:i + input_size])
        y.append(series[i + input_size:i + input_size + output_size])
    return torch.tensor(np.array(X)), torch.tensor(np.array(y))


def get_data(hs, lat, lon, folder_path, time_start, step):
    point_data_in = []
    point_data_out = []
    file_names = os.listdir(folder_path)
    time_index = int(time_start)
    for file_name in file_names:
        data = np.loadtxt(folder_path + '/' + file_name)
        data = data[:, [0, 1, 2, 3, 4, 8]]
        data = data[data[:, 5] < 50]
        data[:, 4] = np.round(data[:, 4] / 30) * 30
        mask = data[:, 4] == 60
        data[mask, 3] += 1
        data[mask, 4] = 0

        # data[:, 4] = data[:, 4] - 10
        data = pd.DataFrame(data, columns=['Year', 'Month', 'Day', 'Hour', 'Minute', 'WaveHeight'])

        # 将时间列组合为一个datetime对象
        data['Datetime'] = pd.to_datetime(data[['Year', 'Month', 'Day', 'Hour', 'Minute']])

        # 设置时间为索引
        data.set_index('Datetime', inplace=True)
        data = data[~data.index.duplicated(keep='first')]
        start_date = datetime(time_index, 1, 1, 0, 0, 0).strftime("%Y-%m-%d %H:%M:%S")
        end_date = datetime(time_index, 12, 31, 23, 0, 0).strftime("%Y-%m-%d %H:%M:%S")
        # 生成完整的时间范围
        time_min = data.index.min()
        # 如果分钟数是 30
        if time_min.minute == 30:
            # 向前增加 30 分钟
            time_min = time_min + pd.Timedelta(minutes=30)
        time_max = data.index.max()
        # 如果分钟数是 30
        if time_max.minute == 30:
            # 向前增加 30 分钟
            time_max = time_max + pd.Timedelta(minutes=30)
        full_time_range = pd.date_range(start=time_min, end=time_max, freq='60T')
        time_index += 1
        # print(full_time_range)
        # 重新索引以找到缺失的数据
        data = data.reindex(full_time_range)
        missing_values_count = data['WaveHeight'].isnull().sum()
        missing_dates = data[data['WaveHeight'].isnull()].index
        for i in range(len(missing_dates)):
            time = missing_dates[i]
            value = hs.sel(valid_time=time, latitude=lat, longitude=lon, method='nearest').values
            data.loc[time, 'WaveHeight'] = value

        # print(missing_dates)
        # 用前一个数据点的值填充缺失值
        # data['WaveHeight'].fillna(method='ffill', inplace=True)
        Time = slice(data.index.min().strftime("%Y-%m-%d %H:%M:%S"), data.index.max().strftime("%Y-%m-%d %H:%M:%S"))
        data = data.values
        hs_point_part = data[:, 5]
        # hs_point_part = hs.sel(latitude=lat, longitude=lon, method='nearest')
        # hs_point_part = hs_point_part.sel(valid_time=Time).values
        point_data_in_part, point_data_out_part = prepare_data(hs_point_part, t_in, t_out, step)
        point_data_in.append(point_data_in_part)
        point_data_out.append(point_data_out_part)
    point_data_in = torch.tensor(np.expand_dims(np.concatenate(point_data_in, axis=0), axis=2))
    point_data_out = torch.tensor(np.concatenate(point_data_out, axis=0))
    return point_data_in, point_data_out


def read_split_data():
    data1 = xr.open_dataset('region/wave_15_17.nc')
    data2 = xr.open_dataset('region/wave_18_20.nc')
    data3 = xr.open_dataset('region/wave_21_24.nc')
    data = xr.concat([data1, data2, data3], dim='valid_time')
    data = data.sortby('valid_time')
    hs = data['swh']
    lat = 26.970
    lon = -96.679
    folder_path = 'buoy_data/42020'
    point_data_in_train, point_data_out_train = get_data(hs, lat, lon, folder_path, 2020, 8)
    folder_path = 'buoy_data_test/42020'
    point_data_in_test, point_data_out_test = get_data(hs, lat, lon, folder_path, 2023, 1)
    # num_disorder = 1
    # np.random.seed(num_disorder)
    # data_num = point_data_in.shape[0]
    # index = np.arange(data_num)  # 生成下标
    # np.random.shuffle(index)
    # point_data_in = point_data_in[index]
    # point_data_out = point_data_out[index]
    #
    # data_train_number = int(len(point_data_in) * 0.8)
    # data_valid_number = int(len(point_data_in) - data_train_number)
    # data_train_input, data_valid_input = torch.split(point_data_in, [data_train_number, data_valid_number])
    # data_train_out, data_valid_out = torch.split(point_data_out, [data_train_number, data_valid_number])

    print("{} data for training.".format(point_data_in_train.shape[0]))
    print("{} data for validation.".format(point_data_in_test.shape[0]))
    return point_data_in_train, point_data_in_test, point_data_out_train, point_data_out_test


class PearsonCorrelationLoss(nn.Module):
    def __init__(self):
        super(PearsonCorrelationLoss, self).__init__()

    def forward(self, y_true, y_pred):
        # Ensure input is flattened to 1D
        y_true = y_true.view(-1)
        y_pred = y_pred.view(-1)

        # Compute the mean of true and predicted values
        mean_y_true = torch.mean(y_true)
        mean_y_pred = torch.mean(y_pred)

        # Compute deviations from the mean
        y_true_diff = y_true - mean_y_true
        y_pred_diff = y_pred - mean_y_pred

        # Compute covariance between y_true and y_pred
        covariance = torch.sum(y_true_diff * y_pred_diff)

        # Compute standard deviations of y_true and y_pred
        std_y_true = torch.sqrt(torch.sum(y_true_diff ** 2))
        std_y_pred = torch.sqrt(torch.sum(y_pred_diff ** 2))

        # Compute the Pearson correlation coefficient
        correlation = covariance / (std_y_true * std_y_pred)

        # Pearson loss as 1 - correlation
        loss = 1 - correlation
        return loss


def train_one_epoch(model, optimizer, data, device, epoch):
    model.train()
    loss_function = nn.L1Loss()
    loss_cor = PearsonCorrelationLoss()
    accu_loss = torch.zeros(1).to(device)  #
    accu_loss_cor = torch.zeros(1).to(device)  #
    optimizer.zero_grad()
    data_train = tqdm(data, file=sys.stdout)
    for step, data_ws in enumerate(data_train):
        input, out = data_ws
        input = input.type(torch.FloatTensor)
        out = out.type(torch.FloatTensor)
        pred = model(input.to(device))
        # delta_p = pred - input[:, -1].to(device)
        # delta_r = out.to(device) - input[:, -1].to(device)
        loss_v = loss_function(pred.to(device), out.to(device))
        # loss_r = loss_cor(delta_p.to(device), delta_r.to(device))
        loss = loss_v
        loss.backward()
        accu_loss += loss.detach()
        # accu_loss_cor += loss_r.detach()
        data_train.desc = "[train epoch {}] loss: {:.2f} cor: {:.2f}".format(epoch, accu_loss.item() / (step + 1),  1 - accu_loss_cor.item() / (step + 1))

        if not torch.isfinite(loss):
            print('\nWARNING: non-finite loss, ending training, check your dataset. \n', loss)
            sys.exit(1)
        optimizer.step()
        optimizer.zero_grad()
    return accu_loss.item() / (step + 1)


@torch.no_grad()
def evaluate(model, data, device, epoch):
    loss_function = torch.nn.L1Loss()
    loss_cor = PearsonCorrelationLoss()
    model.eval()
    accu_loss = torch.zeros(1).to(device)
    accu_loss_cor = torch.zeros(1).to(device)  #
    data_train = tqdm(data, file=sys.stdout)
    for step, data_ws in enumerate(data_train):
        input, out = data_ws
        input = input.type(torch.FloatTensor)
        out = out.type(torch.FloatTensor)
        pred = model(input.to(device))
        # delta_p = pred - input[:, -1].to(device)
        # delta_r = out.to(device) - input[:, -1].to(device)
        loss_v = loss_function(pred.to(device), out.to(device))
        # loss_r = loss_cor(delta_p.to(device), delta_r.to(device))
        loss = loss_v
        # loss = loss_function(pred.to(device), out.to(device))
        accu_loss += loss
        # accu_loss_cor += loss_r
        data_train.desc = "[valid epoch {}] loss: {:.4f} cor: {:.4f}".format(epoch, accu_loss.item() / (step + 1),  1 - accu_loss_cor.item() / (step + 1))
    return accu_loss.item() / (step + 1)

