import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import os

# =========================
# 1. 路径配置（按你本地设置）
# =========================
RESULT_DIR = r"results\UNZ_GHI_60_12_iTransformer_custom_S_ft60_sl30_ll12_pl512_dm8_nh2_el1_dl2048_df1_fctimeF_ebTrue_dttest_projection_0"
RAW_CSV    = r"data\UNZ Minute(1).csv"
TARGET_COL = "Avg GHI_Avg(W/m^2)"

SEQ_LEN   = 60
PRED_LEN  = 12

# =========================
# 2. 加载 true.npy / pred.npy
# =========================
true = np.load(os.path.join(RESULT_DIR, "true.npy"))   # (N,12,20)
pred = np.load(os.path.join(RESULT_DIR, "pred.npy"))

print("true shape:", true.shape)
print("pred shape:", pred.shape)

# =========================
# 3. 从 CSV 获取目标列的 index
# =========================
df = pd.read_csv(RAW_CSV)
all_cols = df.columns.tolist()

try:
    ghi_idx = all_cols.index(TARGET_COL) - 1    # 减 1 因为 dataset 会去掉 date 列
except:
    raise ValueError(f"❌ CSV 中未找到列名：{TARGET_COL}")

print(f"GHI 列在特征中的通道 index = {ghi_idx}")

# =========================
# 4. 取出 GHI 通道 (N,12)
# =========================
true = true[:,:, ghi_idx]
pred = pred[:,:, ghi_idx]

print("true(GHI) shape =", true.shape)
print("pred(GHI) shape =", pred.shape)

# =========================
# 5. 重建 scaler（按训练方式）
# =========================
values = df[[TARGET_COL]].values.astype(float)

N = len(values)
n_train = int(N * 0.7)

train_data = values[:n_train]   # (train_len, 1)

scaler = StandardScaler()
scaler.fit(train_data)

mean = scaler.mean_[0]
std  = scaler.scale_[0]

print("Scaler mean:", mean)
print("Scaler std :", std)

# =========================
# 6. 反归一化
# =========================
true_real = true * std + mean
pred_real = pred * std + mean

# =========================
# 7. 合成滑动窗口序列
# =========================
def merge_seq(data_2d):
    N, P = data_2d.shape
    out = np.zeros(N + P - 1)
    cnt = np.zeros(N + P - 1)
    for i in range(N):
        out[i:i+P] += data_2d[i]
        cnt[i:i+P] += 1
    cnt[cnt == 0] = 1
    return out / cnt

true_final = merge_seq(true_real)
pred_final = merge_seq(pred_real)

# =========================
# 8. 保存 CSV
# =========================
out = pd.DataFrame({
    "true_GHI": true_final,
    "pred_GHI": pred_final
})

save_path = "forecast_unscaled_GHI.csv"
out.to_csv(save_path, index=False, encoding="utf-8-sig")

print("Saved:", os.path.abspath(save_path))
