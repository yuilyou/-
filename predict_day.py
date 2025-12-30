import argparse
import os
from datetime import timedelta
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from experiments.exp_long_term_forecasting import Exp_Long_Term_Forecast
from data_provider.data_loader import time_features as time_features_impl


# =========================================================
# 1. 生成 args（保持与 run.py 完全兼容）
# =========================================================
def build_args():
    parser = argparse.ArgumentParser()

    # ------------------ 基本参数 ------------------
    parser.add_argument('--is_training', type=int, default=0)
    parser.add_argument('--model_id', type=str, default='UNZ_GHI_60_12')
    parser.add_argument('--model', type=str, default='iTransformer')

    # ------------------ 数据设置 ------------------
    parser.add_argument('--data', type=str, default='custom')
    parser.add_argument('--root_path', type=str, default='./data/')
    parser.add_argument('--data_path', type=str, default='UNZ Minute.csv')
    parser.add_argument('--features', type=str, default='S')  # ⭐ 单变量预测模式
    parser.add_argument('--target', type=str, default='Avg GHI_Avg(W/m^2)')
    parser.add_argument('--freq', type=str, default='t')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/')

    # ------------------ 序列长度 ------------------
    parser.add_argument('--seq_len', type=int, default=60)
    parser.add_argument('--label_len', type=int, default=30)
    parser.add_argument('--pred_len', type=int, default=12)

    # ------------------ 模型输入输出维 ------------------
    parser.add_argument('--enc_in', type=int, default=1)
    parser.add_argument('--dec_in', type=int, default=1)
    parser.add_argument('--c_out', type=int, default=1)

    # ------------------ 模型结构 ------------------
    parser.add_argument('--d_model', type=int, default=512)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--e_layers', type=int, default=2)
    parser.add_argument('--d_layers', type=int, default=1)
    parser.add_argument('--d_ff', type=int, default=2048)
    parser.add_argument('--moving_avg', type=int, default=25)
    parser.add_argument('--factor', type=int, default=1)
    parser.add_argument('--distil', type=bool, default=True)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--embed', type=str, default='timeF')
    parser.add_argument('--activation', type=str, default='gelu')
    parser.add_argument('--output_attention', type=bool, default=False)

    # ------------------ 训练参数 ------------------
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--itr', type=int, default=1)
    parser.add_argument('--train_epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--des', type=str, default='test')
    parser.add_argument('--loss', type=str, default='MSE')
    parser.add_argument('--lradj', type=str, default='type1')
    parser.add_argument('--use_amp', type=bool, default=False)

    # ------------------ GPU 设置 ------------------
    parser.add_argument('--use_gpu', type=bool, default=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--use_multi_gpu', type=bool, default=False)
    parser.add_argument('--devices', type=str, default='0')

    # ------------------ 额外设置（你缺的全在这里） ------------------
    parser.add_argument('--exp_name', type=str, default='MTSF')
    parser.add_argument('--channel_independence', type=bool, default=False)
    parser.add_argument('--inverse', type=bool, default=False)
    parser.add_argument('--class_strategy', type=str, default='projection')

    # ⭐ iTransformer 需要的字段（你缺的）
    parser.add_argument('--use_norm', type=int, default=1)
    parser.add_argument('--target_root_path', type=str, default='./data/')
    parser.add_argument('--target_data_path', type=str, default='UNZ Minute.csv')
    parser.add_argument('--efficient_training', type=bool, default=False)
    parser.add_argument('--partial_start_index', type=int, default=0)

    args = parser.parse_args([])

    # GPU
    args.use_gpu = torch.cuda.is_available()
    args.device = torch.device(f"cuda:{args.gpu}" if args.use_gpu else "cpu")
    print("Use GPU:" if args.use_gpu else "Use CPU:", args.device)

    return args



# =========================================================
# 2. 载入模型
# =========================================================
def build_model(args):

    exp = Exp_Long_Term_Forecast(args)
    model = exp.model.to(args.device)

    ii = 0
    setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
        args.model_id, args.model, args.data, args.features, args.seq_len,
        args.label_len, args.pred_len, args.d_model, args.n_heads, args.e_layers,
        args.d_layers, args.d_ff, args.factor, args.embed, args.distil,
        args.des, args.class_strategy, ii)

    ckpt = os.path.join(args.checkpoints, setting, "checkpoint.pth")

    if os.path.exists(ckpt):
        print("Loading checkpoint:", ckpt)
        model.load_state_dict(torch.load(ckpt, map_location=args.device))
    else:
        print("⚠ 未找到 checkpoint，使用随机初始化模型")

    model.eval()
    return model


# =========================================================
# 3. 滚动预测未来 1440 分钟
# =========================================================
def rolling_predict_day(model, args, future_steps=1440):

    df = pd.read_csv(os.path.join(args.root_path, args.data_path))
    df['date'] = pd.to_datetime(df['date'], dayfirst=True)

    y = df[args.target].values.astype(np.float32)
    times = df['date'].values

    seq_len = args.seq_len
    label_len = args.label_len
    pred_len = args.pred_len

    # 初始窗口
    window_y = y[-seq_len:].copy()
    window_t = pd.DatetimeIndex(times[-seq_len:])

    preds = []
    pred_times = []

    for _ in range(future_steps):

        # ---------------- Encoder ----------------
        x_enc = torch.tensor(window_y, dtype=torch.float32).reshape(1, seq_len, 1).to(args.device)
        enc_stamp = time_features_impl(window_t, freq=args.freq).transpose(1, 0)
        x_mark_enc = torch.tensor(enc_stamp, dtype=torch.float32).unsqueeze(0).to(args.device)

        # ---------------- Decoder ----------------
        last_t = window_t[-1]
        dec_times = list(window_t[-label_len:])

        dec_times.append(last_t + timedelta(minutes=1))  # 只预测1步窗口
        dec_times = pd.DatetimeIndex(dec_times)

        dec_stamp = time_features_impl(dec_times, freq=args.freq).transpose(1, 0)
        x_mark_dec = torch.tensor(dec_stamp, dtype=torch.float32).unsqueeze(0).to(args.device)

        # decoder 输入：label + zero
        dec_value = np.concatenate([
            window_y[-label_len:].reshape(label_len, 1),
            np.zeros((1, 1), dtype=np.float32)
        ], axis=0)

        x_dec = torch.tensor(dec_value, dtype=torch.float32).unsqueeze(0).to(args.device)

        # ---------------- forward ----------------
        with torch.no_grad():
            out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
            if isinstance(out, tuple):
                out = out[0]

        next_pred = out[0, -1, 0].item()
        next_time = last_t + timedelta(minutes=1)

        preds.append(next_pred)
        pred_times.append(next_time)

        # 滚动
        window_y = np.append(window_y[1:], next_pred)
        window_t = pd.DatetimeIndex(list(window_t[1:]) + [next_time])

    result = pd.DataFrame({"date": pred_times, "pred": preds})
    result.to_csv("predict_1day.csv", index=False)
    print("Saved predict_1day.csv")
    return pred_times, preds


# =========================================================
# 4. 绘图
# =========================================================
def plot_prediction(times, preds):
    plt.figure(figsize=(12, 5))
    plt.plot(times, preds, label="forecast")
    plt.grid(True)
    plt.legend()
    plt.savefig("predict_1day.png", dpi=150)
    print("Saved predict_1day.png")


if __name__ == "__main__":
    args = build_args()
    model = build_model(args)
    times, preds = rolling_predict_day(model, args, 1440)
    plot_prediction(times, preds)
