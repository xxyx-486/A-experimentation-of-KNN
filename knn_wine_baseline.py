# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ========== 0. 路径配置（如数据位置不同，改这里即可） ==========
DATA_PATH = "wine.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.3
K = 5  # 邻居数


# ========== 1. 加载数据 ==========
df = pd.read_csv(DATA_PATH)
print("数据集形状:", df.shape)
print("标签分布:\n", df["class"].value_counts().sort_index(), "\n")

# 最后一列是标签 class，其余 13 列为特征
X = df.drop(columns=["class"]).values
y = df["class"].values


# ========== 2. 标准化（KNN 对量纲敏感，必须做） ==========
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# ========== 3. 划分训练 / 测试集 ==========
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print(f"训练集: {X_train.shape[0]} 条 | 测试集: {X_test.shape[0]} 条\n")


# ========== 4. KNN 训练（基线：欧氏距离，k=5） ==========
print("=" * 50)
print("【基线模型】KNN(k=5, metric=euclidean)")
print("=" * 50)
knn = KNeighborsClassifier(n_neighbors=K, metric="euclidean")
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)

print("测试集准确率: {:.4f}\n".format(accuracy_score(y_test, y_pred)))
print("混淆矩阵:\n", confusion_matrix(y_test, y_pred), "\n")
print("分类报告:\n", classification_report(y_test, y_pred))


# ========== 5. 距离度量对比（呼应题目要求 2） ==========
print("=" * 50)
print("【距离度量对比】k=5，仅替换 metric")
print("=" * 50)
dist_configs = {
    "euclidean (欧氏, p=2)": dict(metric="euclidean"),
    "manhattan (曼哈顿, p=1)": dict(metric="manhattan"),
    "minkowski (闵可夫斯基, p=3)": dict(metric="minkowski", p=3),
}

results = []
for name, kw in dist_configs.items():
    clf = KNeighborsClassifier(n_neighbors=K, **kw)
    clf.fit(X_train, y_train)
    acc = clf.score(X_test, y_test)
    results.append((name, acc))
    print(f"{name:32s} -> 测试集准确率: {acc:.4f}")

best = max(results, key=lambda x: x[1])
print(f"\n当前设置下最优距离度量: {best[0]}  (acc={best[1]:.4f})")
