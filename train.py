import os
import math
import argparse
import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import Dataset

import utils
from model import TimeSeriesANN
from model import Transformer
from model import TCN
from model import PatchTST
from model import ARModel, LSTM
from utils import read_split_data, train_one_epoch, evaluate

#  tensorboard.exe --logdir=
os.environ["CUDA_VISIBLE_DEVICES"] = "0"


class MyDataSet(Dataset):
    """自定义数据集"""

    def __init__(self, input, out, transform=None):
        self.input = input
        self.out = out
        self.transform = transform

    def __len__(self):
        return len(self.input)

    def __getitem__(self, item):
        Input = self.input[item]
        Out = self.out[item]
        return Input, Out


def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    if os.path.exists("./weights1") is False:
        os.makedirs("./weights1")
    data_train_input, data_valid_input, data_train_out, data_valid_out = read_split_data()
    train_dataset = MyDataSet(input=data_train_input, out=data_train_out)
    valid_dataset = MyDataSet(input=data_valid_input, out=data_valid_out)
    batch_size = args.batch_size
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])  # number of workers

    train_data = torch.utils.data.DataLoader(train_dataset,
                                             batch_size=batch_size,
                                             shuffle=True,
                                             pin_memory=True,
                                             num_workers=nw)
    vali_data = torch.utils.data.DataLoader(valid_dataset,
                                            batch_size=batch_size,
                                            shuffle=True,
                                            pin_memory=True,
                                            num_workers=nw)
    # 初始化模型
    input_dim = 1
    model_dim = 64
    n_heads = 8
    num_layers = 4
    output_dim = 24  # 预测一个值

    model = Transformer(input_dim, model_dim, n_heads, num_layers, output_dim).to(device)
    # input_size = 1  # 输入特征的维度
    # hidden_size = 64  # LSTM 隐藏层单元数
    # output_size = 24  # 输出特征的维度
    # num_layers = 2  # LSTM 层数
    # model = LSTM(input_size, hidden_size, num_layers, output_size).to(device)

    # model = TimeSeriesANN(input_size=24, output_size=24).to(device)
    # input_size = 1  # 输入特征数量
    # output_size = 1  # 预测的时刻数
    # kernel_size = 3
    # num_channels = [64, 128, 256]  # TCN 层的输出通道数
    #
    # # 初始化模型
    # model = TCN(input_size, output_size, num_channels, kernel_size).to(device)
    # input_dim = 1  # Number of features in input
    # hidden_dim = 64
    # num_layers = 4
    # num_heads = 8
    # patch_size = 16
    # forecast_horizon = 1
    #
    # # Instantiate model
    # model = PatchTST(input_dim, hidden_dim, num_layers, num_heads, patch_size, forecast_horizon).to(device)
    # model = ARModel(24).to(device)
    #

    # model = TimeSeriesTransformer(input_dim, model_dim, num_heads, num_layers, output_dim)

    if args.weights != "":
        assert os.path.exists(args.weights), "weights file: '{}' not exist.".format(args.weights)
        weights_dict = torch.load(args.weights, map_location=device)
        print(model.load_state_dict(weights_dict, strict=False))

    pg = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(pg, lr=args.lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=5E-5, amsgrad=False)
    # 学习率衰减策略，lr=lr*x x=((1+cos(epoch*pi/epochs))/2)*(1-lrf)+lrf;
    lf = lambda x: ((1 + math.cos(x * math.pi / args.epochs)) / 2) * (1 - args.lrf) + args.lrf  # cosine
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
    loss_best = 100
    loss_best_index = 0
    for epoch in range(args.epochs):
        # train
        train_one_epoch(model=model,
                        optimizer=optimizer,
                        data=train_data,
                        device=device,
                        epoch=epoch)

        scheduler.step()

        # validate
        loss = evaluate(model=model,
                 data=vali_data,
                 device=device,
                 epoch=epoch)
        if loss < loss_best:
            loss_best = loss
            loss_best_index = epoch+1
            torch.save(model.state_dict(), "./weights1/model-best-42020-24-Transformer.pt")
        # if (epoch + 1) % 50 == 0 or epoch == 0:
        torch.save(model.state_dict(), "./weights1/model-{}.pt".format(epoch + 1))
        print(loss_best_index, loss_best)
    print(loss_best_index, loss_best)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)  # 0.001
    parser.add_argument('--lrf', type=float, default=0.01)
    parser.add_argument('--weights', type=str, default=r"",
                        help='initial weights path')  # E:\PythonProject\TRFexercise\VIT_Change\预训练权重\model-1500.pth
    # 是否冻结权重
    parser.add_argument('--freeze-layers', type=bool, default=False)
    parser.add_argument('--device', default='cuda:0', help='device id (i.e. 0 or 0,1 or cpu)')

    opt = parser.parse_args()

    main(opt)
