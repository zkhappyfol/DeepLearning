import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# 1. 加载数据集
# 鸢尾花数据集是 scikit-learn 内置的一个经典数据集
iris = datasets.load_iris()
X = iris.data  # 特征数据 (花萼长度、花萼宽度、花瓣长度、花瓣宽度)
y = iris.target # 标签数据 (0, 1, 2 代表三种不同的鸢尾花)
target_names = iris.target_names # 鸢尾花种类名称

print("数据集特征示例 (前5行):")
print(X[:5])
print("\n数据集标签示例 (前5行):")
print(y[:5])
print("\n鸢尾花种类名称:", target_names)

# 2. 划分训练集和测试集
# 我们将数据集分成两部分：一部分用于训练模型（70%），一部分用于评估模型（30%）
# random_state 是为了保证每次运行代码划分的结果都一样
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=99)

print(f"\n训练集样本数量: {len(X_train)}")
print(f"测试集样本数量: {len(X_test)}")

# 3. 创建 K-NN 分类器并进行训练（这一步在 K-NN 中非常简单，就是存储数据）
# 这里我们选择 K=3
k = 7
knn_classifier = KNeighborsClassifier(n_neighbors=k)

# fit 方法就是 K-NN 的“训练”过程，它只是简单地记住训练集的数据
knn_classifier.fit(X_train, y_train)

print(f"\nK-NN 模型已创建，K 值为: {k}")

# 4. 进行预测
y_pred = knn_classifier.predict(X_test)

print("\n实际标签 (前10个):", y_test[:10])
print("预测标签 (前10个):", y_pred[:10])

# 5. 评估模型性能
accuracy = accuracy_score(y_test, y_pred)
print(f"\n模型在测试集上的准确率: {accuracy:.2f}") # 精确到两位小数

# 6. 可视化（仅选取两个特征进行二维可视化以便理解）
# 由于鸢尾花数据集有4个特征，直接可视化比较困难，我们这里只取前两个特征做示意图
# 这是一个简化的可视化，实际分类是在4维空间中进行的
plt.figure(figsize=(10, 7))

# 绘制训练集数据
for i, target_name in enumerate(target_names):
    plt.scatter(X_train[y_train == i, 0], X_train[y_train == i, 1], label=f'Train: {target_name}', alpha=0.7)

# 绘制测试集数据（用不同形状表示，更容易区分）
for i, target_name in enumerate(target_names):
    plt.scatter(X_test[y_test == i, 0], X_test[y_test == i, 1], label=f'Test: {target_name}',
                marker='x', s=100, linewidth=2)

plt.xlabel(iris.feature_names[0])
plt.ylabel(iris.feature_names[1])
plt.title(f'K-NN Classification (K={k}) on Iris Dataset (2 features for visualization)')
plt.legend()
plt.grid(True)
plt.show()

# 7. 尝试用模型预测一个全新的样本
# 例如：一个花萼长度5.0, 花萼宽度3.5, 花瓣长度1.4, 花瓣宽度0.2的样本
#new_flower_features = np.array([[5.0, 3.5, 1.4, 0.2]])
new_flower_features = np.array([[6.9, 3.1, 5.4, 2.0]])

predicted_species_index = knn_classifier.predict(new_flower_features)
predicted_species_name = target_names[predicted_species_index[0]]

print(f"\n新的鸢尾花样本 {new_flower_features[0]} 被预测为: {predicted_species_name}")