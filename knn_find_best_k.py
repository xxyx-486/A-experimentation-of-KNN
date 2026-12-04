# -*- coding: utf-8 -*-
"""
扫描 K=1~30，对比欧氏/曼哈顿距离下的测试集准确率，画出辅助曲线并标出最佳 K。
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

# 中文字体（Windows）
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

DATA_PATH = "wine.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.3

# ---- 数据加载 / 标准化 / 划分（与基线完全一致）----
df = pd.read_csv(DATA_PATH)
X = df.drop(columns=["class"]).values
y = df["class"].values
X_scaled = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

# ---- 扫描 K ----
krange = list(range(1, 31))
acc_euc, acc_man = [], []
for k in krange:
    clf_e = KNeighborsClassifier(n_neighbors=k, metric="euclidean").fit(X_train, y_train)
    clf_m = KNeighborsClassifier(n_neighbors=k, metric="manhattan").fit(X_train, y_train)
    acc_euc.append(clf_e.score(X_test, y_test))
    acc_man.append(clf_m.score(X_test, y_test))

# 打印表格
print(f"{'K':>3} | {'euclidean':>9} | {'manhattan':>9}")
print("-" * 30)
for k, a, b in zip(krange, acc_euc, acc_man):
    print(f"{k:>3} | {a:>9.4f} | {b:>9.4f}")

best_e = krange[int(np.argmax(acc_euc))]
best_m = krange[int(np.argmax(acc_man))]
print(f"\n欧氏距离最佳 K = {best_e}  (acc={max(acc_euc):.4f})")
print(f"曼哈顿距离最佳 K = {best_m}  (acc={max(acc_man):.4f})")

# ---- 画图保存 PNG ----
fig, ax = plt.subplots(figsize=(10, 6), dpi=130)
ax.plot(krange, acc_euc, "o-", color="#2E86AB", label="euclidean (欧氏)", linewidth=1.8, markersize=4)
ax.plot(krange, acc_man, "s-", color="#E07A5F", label="manhattan (曼哈顿)", linewidth=1.8, markersize=4)

# 标最佳点
ax.scatter([best_e], [max(acc_euc)], s=120, facecolors="none", edgecolors="#2E86AB", linewidths=2, zorder=5)
ax.scatter([best_m], [max(acc_man)], s=120, facecolors="none", edgecolors="#E07A5F", linewidths=2, zorder=5)
ax.annotate(f"best K={best_e}\nacc={max(acc_euc):.4f}", xy=(best_e, max(acc_euc)),
            xytext=(best_e+1, max(acc_euc)-0.02), fontsize=9, color="#2E86AB")
ax.annotate(f"best K={best_m}\nacc={max(acc_man):.4f}", xy=(best_m, max(acc_man)),
            xytext=(best_m+1, max(acc_man)+0.005), fontsize=9, color="#E07A5F")

ax.set_xlabel("K (邻居数)")
ax.set_ylabel("测试集准确率")
ax.set_title("Wine 数据集 KNN：K 值 - 测试集准确率曲线 (test_size=0.3, random_state=42)")
ax.set_xticks(krange)
ax.set_ylim(0.85, 1.01)
ax.grid(alpha=0.3, linestyle="--")
ax.legend(loc="lower right")
plt.tight_layout()
out = "best_k_curve.png"
plt.savefig(out)
print(f"\n图已保存: {out}")
