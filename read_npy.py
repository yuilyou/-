import numpy as np

metrics = np.load("results\\UNZ_GHI_60_12_iTransformer_custom_S_ft60_sl30_ll12_pl512_dm8_nh2_el1_dl2048_df1_fctimeF_ebTrue_dttest_projection_0\metrics.npy", allow_pickle=True)

print(metrics)
