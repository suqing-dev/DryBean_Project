import pandas as pd

df1 = pd.read_csv("./data/Dry_Bean_Dataset_Dirty_train.csv")
df2 = pd.read_csv("./data/Dry_Bean_Dataset_Dirty_val.csv")
df3 = pd.read_csv("./data/Dry_Bean_Dataset_Dirty_test.csv")
full_df = pd.concat([df1, df2, df3], axis=0, ignore_index=True)
# 保存完整总数据集
full_df.to_csv("./data/Dry_Bean_Dataset_Dirty.csv", index=False)
print("合并完成，总样本数：", len(full_df))