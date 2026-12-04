# -*- coding: utf-8 -*-
"""
算法验证：手写KNN核心逻辑，和sklearn库函数对比准确率
步骤：
1. 算距离（欧氏距离）
2. 找最近的K个邻居
3. 投票决定类别
4. 和sklearn对比
"""
import numpy as np
import csv
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier


def load_data():
    X_list, y_list = [], []
    with open('wine.csv', 'r') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            X_list.append([float(v) for v in row[:-1]])
            y_list.append(int(row[-1]))
    return np.array(X_list), np.array(y_list)


def my_knn_predict_one(X_train, y_train, x, k):
    """手写KNN预测单个样本"""
    # 第一步：算x到每个训练样本的欧氏距离
    dists = []
    for i in range(len(X_train)):
        d = np.sqrt(np.sum((X_train[i] - x) ** 2))
        dists.append((d, y_train[i]))

    # 第二步：按距离排序，取最近的k个
    dists.sort(key=lambda t: t[0])
    top_k = dists[:k]

    # 第三步：投票，取出现最多的类别
    labels = [label for _, label in top_k]
    return Counter(labels).most_common(1)[0][0]


def my_knn_predict_all(X_train, y_train, X_test, k):
    """批量预测"""
    result = []
    for x in X_test:
        result.append(my_knn_predict_one(X_train, y_train, x, k))
    return np.array(result)


def main():
    X, y = load_data()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, train_size=124, test_size=54, random_state=42, stratify=y
    )
    k = 5

    print("===== 手写KNN =====")
    my_pred = my_knn_predict_all(X_train, y_train, X_test, k)
    my_acc = np.mean(my_pred == y_test)
    print(f"手写KNN准确率: {my_acc:.4f}")

    print("\n===== sklearn库函数 =====")
    sk = KNeighborsClassifier(n_neighbors=k)
    sk.fit(X_train, y_train)
    sk_pred = sk.predict(X_test)
    sk_acc = sk.score(X_test, y_test)
    print(f"sklearn KNN准确率: {sk_acc:.4f}")

    print("\n===== 对比结果 =====")
    if np.array_equal(my_pred, sk_pred):
        print("✓ 预测结果完全一致，说明手写KNN逻辑正确！")
    else:
        diff = np.where(my_pred != sk_pred)[0]
        print(f"✗ 有{len(diff)}个样本不一致，位置：{diff}")
        print("可能原因：距离公式不同 / 平局处理方式不同 / 数据预处理不一致")


if __name__ == '__main__':
    main()
