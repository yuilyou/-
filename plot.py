import pandas as pd
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

# ======================
# 修改为你的 CSV 路径
# ======================
csv_path = r"forecast_unscaled.csv"

df = pd.read_csv(csv_path)
true = df["true_GHI"].values
pred = df["pred_GHI"].values

# ======================
# 创建 Figure（不使用 pyplot）
# ======================
fig = Figure(figsize=(15, 5), dpi=200)
canvas = FigureCanvas(fig)
ax = fig.add_subplot(111)

ax.plot(true, label="True GHI", linewidth=1)
ax.plot(pred, label="Predicted GHI", linewidth=1)
ax.set_title("iTransformer Forecast vs True (Unscaled GHI)")
ax.set_xlabel("Time Index")
ax.set_ylabel("GHI (W/m^2)")
ax.grid(True)
ax.legend()

# ======================
# 保存图像（绝不会崩溃）
# ======================
save_path = "GHI_forecast_plot(1).png"
fig.savefig(save_path)

print("图像已成功保存：", save_path)
