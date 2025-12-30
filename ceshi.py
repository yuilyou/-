import numpy as np
import os

result_dir = r"results\UNZ_GHI_60_12_iTransformer_custom_S_ft60_sl30_ll12_pl512_dm8_nh2_el1_dl2048_df1_fctimeF_ebTrue_dttest_projection_0"
metrics_path = os.path.join(result_dir, "metrics.npy")

data = np.load(metrics_path, allow_pickle=True)

print("=== metrics.npy 内容类型 ===")
print(type(data))

# ① 是字典
if isinstance(data, dict):
    print("内容为 dict：")
    for k, v in data.items():
        print(k, ":", v)

# ② 是数组（最常见）
elif isinstance(data, np.ndarray):
    print("内容为 ndarray，shape =", data.shape)
    print(data)

# ③ 是 Python 对象（被 array 包裹）
else:
    print("内容为其它对象：")
    print(data)
