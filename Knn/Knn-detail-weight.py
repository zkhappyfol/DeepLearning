import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from scipy.spatial.distance import euclidean
from collections import Counter

# --- 1. 数据准备 (同之前) ---
iris = datasets.load_iris()
X = iris.data
y = iris.target
target_names = iris.target_names

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=34)

print(f"训练集样本数量: {len(X_train)}")
print(f"测试集样本数量: {len(X_test)}")
print("-" * 50)

# --- 2. 设置 K 值和投票权重方式 ---
k_value = 20 # 保持 K=20，观察差异
use_distance_weighting = True # 切换为 True 启用距离加权

print(f"当前 K 值设置为: {k_value}")
print(f"是否使用距离加权: {use_distance_weighting}")
print("-" * 50)

# --- 3. 模拟对“一个”测试样本的预测过程 (并记录其在测试集中的索引) ---
print("\n--- 模拟对单个测试样本的预测 ---")

sample_index_to_predict_in_test_set = 0 # 示例索引
test_sample_for_detail = X_test[sample_index_to_predict_in_test_set]
true_label_for_detail = y_test[sample_index_to_predict_in_test_set]
true_label_name_for_detail = target_names[true_label_for_detail]

print(f"待详细分析的测试样本特征: {test_sample_for_detail}")
print(f"该样本的真实类别: {true_label_name_for_detail} (索引: {true_label_for_detail})")

distances_for_detail = []
for i in range(len(X_train)):
    train_sample = X_train[i]
    train_label = y_train[i]
    dist = euclidean(test_sample_for_detail, train_sample)
    distances_for_detail.append((dist, train_label, train_sample))

distances_for_detail.sort(key=lambda x: x[0])
k_nearest_neighbors_for_detail = distances_for_detail[:k_value]

print(f"\n找到的 K={k_value} 个最近邻居 (用于详细分析的样本):")
# neighbor_labels_for_detail = [] # for uniform weighting
weighted_votes = Counter() # 用于距离加权投票

for i, (dist, label, neighbor_sample) in enumerate(k_nearest_neighbors_for_detail):
    neighbor_label_name = target_names[label]
    weight = 1.0 # 默认均匀权重
    if use_distance_weighting and dist > 0: # 距离为0时避免除以0
        weight = 1.0 / dist
    elif use_distance_weighting and dist == 0: # 如果距离为0，给一个非常大的权重
        weight = float('inf') # 确保它压倒一切

    print(f"  {i+1}. 距离: {dist:.4f}, 权重: {weight:.4f}, 标签: {neighbor_label_name} (索引: {label}), 特征: {neighbor_sample}")
    weighted_votes[label] += weight

# 多数投票 (均匀权重) 或 加权投票
if use_distance_weighting:
    predicted_label_for_detail = weighted_votes.most_common(1)[0][0]
else:
    neighbor_labels_for_detail = [label for dist, label, _ in k_nearest_neighbors_for_detail]
    label_counts_for_detail = Counter(neighbor_labels_for_detail)
    predicted_label_for_detail = label_counts_for_detail.most_common(1)[0][0]

predicted_label_name_for_detail = target_names[predicted_label_for_detail]

print(f"\n根据 K={k_value} 个邻居{'加权投票' if use_distance_weighting else '多数投票'}，预测该详细分析样本类别为: {predicted_label_name_for_detail} (索引: {predicted_label_for_detail})")
print(f"预测结果与真实标签 {'一致' if predicted_label_for_detail == true_label_for_detail else '不一致'}。")
print("-" * 50)

# --- 4. 模拟对“整个”测试集的预测并评估 (收集预测结果和错误信息) ---
print("\n--- 模拟对整个测试集的预测与评估 ---")

manual_predictions = []
num_correct = 0
incorrect_predictions_indices = []

for test_idx in range(len(X_test)):
    current_test_sample = X_test[test_idx]
    current_true_label = y_test[test_idx]

    current_distances = []
    for train_idx in range(len(X_train)):
        dist = euclidean(current_test_sample, X_train[train_idx])
        current_distances.append((dist, y_train[train_idx]))

    current_distances.sort(key=lambda x: x[0])
    current_k_nearest = current_distances[:k_value]

    current_weighted_votes = Counter()
    for dist, label in current_k_nearest:
        weight = 1.0
        if use_distance_weighting and dist > 0:
            weight = 1.0 / dist
        elif use_distance_weighting and dist == 0:
            weight = float('inf')
        current_weighted_votes[label] += weight
    
    if use_distance_weighting:
        current_predicted_label = current_weighted_votes.most_common(1)[0][0]
    else:
        current_neighbor_labels = [label for dist, label in current_k_nearest]
        current_label_counts = Counter(current_neighbor_labels)
        current_predicted_label = current_label_counts.most_common(1)[0][0]

    manual_predictions.append(current_predicted_label)

    if current_predicted_label == current_true_label:
        num_correct += 1
    else:
        incorrect_predictions_indices.append(test_idx)

manual_accuracy = num_correct / len(X_test)
print(f"手动计算的准确率 (基于 K={k_value}, {'距离加权' if use_distance_weighting else '均匀权重'}): {manual_accuracy:.2f}")

# 使用 scikit-learn 的 K-NN 分类器进行验证
sklearn_weights = 'distance' if use_distance_weighting else 'uniform'
knn_classifier_sklearn = KNeighborsClassifier(n_neighbors=k_value, weights=sklearn_weights)
knn_classifier_sklearn.fit(X_train, y_train)
sklearn_predictions = knn_classifier_sklearn.predict(X_test)
sklearn_accuracy = accuracy_score(y_test, sklearn_predictions)

print(f"scikit-learn 计算的准确率 (基于 K={k_value}, {sklearn_weights} 权重): {sklearn_accuracy:.2f}")

if np.array_equal(manual_predictions, sklearn_predictions):
    print("\n恭喜！手动实现的 K-NN 预测结果与 scikit-learn 完全一致！")
else:
    print("\n注意：手动实现的 K-NN 预测结果与 scikit-learn 存在差异，请检查。")
    # 进一步分析差异的样本
    diff_indices = np.where(manual_predictions != sklearn_predictions)[0]
    print(f"差异发生在 {len(diff_indices)} 个样本上 (索引: {diff_indices})")

# --- 5. 增强可视化 (同之前) ---
# ... (绘图部分保持不变，因为绘图只展示数据点和预测对错，不反映权重差异)
plt.figure(figsize=(12, 8))

# 1. 绘制训练集数据
for i, target_name in enumerate(target_names):
    plt.scatter(X_train[y_train == i, 0], X_train[y_train == i, 1],
                label=f'Train: {target_name}', alpha=0.6, s=50)

# 2. 绘制预测正确的测试集数据
correct_predictions_indices = [i for i in range(len(X_test)) if i not in incorrect_predictions_indices]
X_test_correct = X_test[correct_predictions_indices]
y_test_correct = y_test[correct_predictions_indices]

for i, target_name in enumerate(target_names):
    current_class_correct_indices = np.where(y_test_correct == i)[0]
    plt.scatter(X_test_correct[current_class_correct_indices, 0], X_test_correct[current_class_correct_indices, 1],
                label=f'Test Correct: {target_name}', marker='x', s=100, linewidth=1.5, alpha=0.8)

# 3. 绘制预测错误的测试集数据
X_test_incorrect = X_test[incorrect_predictions_indices]
plt.scatter(X_test_incorrect[:, 0], X_test_incorrect[:, 1],
            label='Test Incorrectly Predicted', marker='^', s=150, linewidth=2, edgecolor='red', facecolors='none')

# 4. 突出显示用于详细分析的单个测试样本
plt.scatter(test_sample_for_detail[0], test_sample_for_detail[1],
            label=f'Detail Sample ({target_names[true_label_for_detail]})',
            marker='*', s=300, color='purple', edgecolor='yellow', linewidth=2, zorder=5)

plt.xlabel(iris.feature_names[0])
plt.ylabel(iris.feature_names[1])
plt.title(f'K-NN Classification (K={k_value}, {"Distance Weighted" if use_distance_weighting else "Uniform Weights"})')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True)
plt.tight_layout()
plt.show()