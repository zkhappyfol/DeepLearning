import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from scipy.spatial.distance import euclidean # 导入欧几里得距离计算函数

# --- 1. 数据准备 (同之前) ---
iris = datasets.load_iris()
X = iris.data
y = iris.target
target_names = iris.target_names

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=99)

print(f"训练集样本数量: {len(X_train)}")
print(f"测试集样本数量: {len(X_test)}")
print("-" * 50)

# --- 2. 设置 K 值 ---
k_value = 5 # 我们可以调整这个K值来观察效果
print(f"当前 K 值设置为: {k_value}")
print("-" * 50)

# --- 3. 模拟对“一个”测试样本的预测过程 ---
print("\n--- 模拟对单个测试样本的预测 ---")

# 随机选择测试集中的一个样本进行演示
# 假设我们选择测试集的第一个样本 (索引为0)
sample_index_to_predict = 0
test_sample = X_test[sample_index_to_predict]
true_label = y_test[sample_index_to_predict]
true_label_name = target_names[true_label]

print(f"待预测的测试样本特征: {test_sample}")
print(f"该样本的真实类别: {true_label_name} (索引: {true_label})")

# 存储距离和对应的训练样本标签
distances = []

# 计算当前测试样本与所有训练样本的距离
for i in range(len(X_train)):
    train_sample = X_train[i]
    train_label = y_train[i]

    # 使用欧几里得距离
    dist = euclidean(test_sample, train_sample)
    distances.append((dist, train_label, train_sample)) # 存储距离、标签和训练样本本身

# 对距离进行排序，找出 K 个最近邻居
distances.sort(key=lambda x: x[0]) # 按照距离（元组的第一个元素）排序
k_nearest_neighbors = distances[:k_value]

print(f"\n找到的 K={k_value} 个最近邻居:")
# 统计投票结果
neighbor_labels = []
for i, (dist, label, neighbor_sample) in enumerate(k_nearest_neighbors):
    neighbor_label_name = target_names[label]
    print(f"  {i+1}. 距离: {dist:.4f}, 标签: {neighbor_label_name} (索引: {label}), 特征: {neighbor_sample}")
    neighbor_labels.append(label)

# 多数投票
from collections import Counter
label_counts = Counter(neighbor_labels)
predicted_label = label_counts.most_common(1)[0][0] # 找出出现次数最多的标签
predicted_label_name = target_names[predicted_label]

print(f"\n根据 K={k_value} 个邻居投票，预测该样本类别为: {predicted_label_name} (索引: {predicted_label})")
print(f"预测结果与真实标签 {'一致' if predicted_label == true_label else '不一致'}。")
print("-" * 50)

# --- 4. 模拟对“整个”测试集的预测并评估 ---
print("\n--- 模拟对整个测试集的预测与评估 ---")

manual_predictions = []
num_correct = 0

# 遍历测试集中的每一个样本
for test_idx in range(len(X_test)):
    current_test_sample = X_test[test_idx]
    current_true_label = y_test[test_idx]

    current_distances = []
    for train_idx in range(len(X_train)):
        dist = euclidean(current_test_sample, X_train[train_idx])
        current_distances.append((dist, y_train[train_idx]))

    current_distances.sort(key=lambda x: x[0])
    current_k_nearest = current_distances[:k_value]

    current_neighbor_labels = [label for dist, label in current_k_nearest]
    current_label_counts = Counter(current_neighbor_labels)
    current_predicted_label = current_label_counts.most_common(1)[0][0]
    manual_predictions.append(current_predicted_label)

    if current_predicted_label == current_true_label:
        num_correct += 1
    # 可以选择打印每个样本的预测结果，但测试集有45个，会比较多
    print(f"测试样本 {test_idx}: 真实={target_names[current_true_label]}, 预测={target_names[current_predicted_label]}")


manual_accuracy = num_correct / len(X_test)
print(f"手动计算的准确率 (基于 K={k_value}): {manual_accuracy:.2f}")

# 使用 scikit-learn 的 K-NN 分类器进行验证 (确保我们的手动实现是正确的)
knn_classifier_sklearn = KNeighborsClassifier(n_neighbors=k_value)
knn_classifier_sklearn.fit(X_train, y_train)
sklearn_predictions = knn_classifier_sklearn.predict(X_test)
sklearn_accuracy = accuracy_score(y_test, sklearn_predictions)

print(f"scikit-learn 计算的准确率 (基于 K={k_value}): {sklearn_accuracy:.2f}")

# 检查手动实现和 scikit-learn 的预测是否完全一致
if np.array_equal(manual_predictions, sklearn_predictions):
    print("\n恭喜！手动实现的 K-NN 预测结果与 scikit-learn 完全一致！")
else:
    print("\n注意：手动实现的 K-NN 预测结果与 scikit-learn 存在差异，请检查。")

# 可视化 (同之前，这里不会因为K值变化而变化，因为我们画的是数据点，不是决策边界)
# 如果想看 K 值对决策边界的影响，需要更复杂的绘图代码，例如绘制特征空间的网格点并预测
plt.figure(figsize=(10, 7))
for i, target_name in enumerate(target_names):
    plt.scatter(X_train[y_train == i, 0], X_train[y_train == i, 1], label=f'Train: {target_name}', alpha=0.7)
for i, target_name in enumerate(target_names):
    plt.scatter(X_test[y_test == i, 0], X_test[y_test == i, 1], label=f'Test: {target_name}',
                marker='x', s=100, linewidth=2)
plt.xlabel(iris.feature_names[0])
plt.ylabel(iris.feature_names[1])
plt.title(f'Iris Dataset Distribution (K={k_value} for reference)')
plt.legend()
plt.grid(True)
plt.show()