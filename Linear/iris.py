import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import random # 导入 random 模块

# vvvvvvvvvvvvvv  在这里添加下面两行 vvvvvvvvvvvvvv
plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决保存图像是负号'-'显示为方块的问题
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

# --- 1. 数据准备 ---
iris = datasets.load_iris()
X = iris.data[:, [2, 3]] 
y = iris.target
target_names = iris.target_names
feature_names = iris.feature_names[2:]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=99)

# --- 2. 创建并训练线性分类器模型 ---
model = LogisticRegression(C=1e5, multi_class='ovr', solver='liblinear')
model.fit(X_train, y_train)

# --- 3. 检查模型学到的参数 W 和 b ---
W = model.coef_
b = model.intercept_

# --- 4. 随机挑选一个样本并进行手动模拟预测 ---
print("-" * 50)
print("--- 手动模拟预测 (随机样本) ---")

# 随机挑选一个测试样本的索引
num_test_samples = len(X_test)
test_sample_index = random.randint(0, num_test_samples - 1)
print(f"随机选择测试集中的第 {test_sample_index} 个样本进行验证。")

sample_features = X_test[test_sample_index]
sample_true_label = y_test[test_sample_index]

print(f"待预测样本的特征 (x): {sample_features}")
print(f"该样本的真实类别: {target_names[sample_true_label]}")

scores = W.dot(sample_features) + b

print("\n手动计算出的三个类别的分数:")
for i, score in enumerate(scores):
    print(f"  - 类别 '{target_names[i]}' 的分数: {score:.4f}")

manual_prediction_index = np.argmax(scores)
manual_prediction_name = target_names[manual_prediction_index]

print(f"\n手动预测结果: 分数最高的类别是 '{manual_prediction_name}'")

# --- 5. 与模型自动预测结果对比 ---
model_prediction_index = model.predict([sample_features])[0]
model_prediction_name = target_names[model_prediction_index]
print(f"模型 model.predict() 的预测结果: '{model_prediction_name}'")

if manual_prediction_index == model_prediction_index:
    print("\n太棒了！手动计算结果与模型预测完全一致！")
else:
    print("\n注意：手动计算结果与模型预测不一致。")
print("-" * 50)


# --- 6. 用代码精准绘制决策边界 (并高亮验证样本) ---
print("正在生成决策边界可视化图...")

x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                     np.arange(y_min, y_max, 0.02))

Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(12, 8))
plt.contourf(xx, yy, Z, cmap=plt.cm.RdYlBu, alpha=0.3)

scatter = plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap=plt.cm.RdYlBu,
            edgecolor='k', marker='o', label='Train')
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap=plt.cm.RdYlBu,
            edgecolor='k', marker='x', s=100, linewidth=2, label='Test')

# 高亮我们用于验证的那个随机样本
plt.scatter(sample_features[0], sample_features[1], 
            marker='*', s=500, color='purple', edgecolor='yellow', 
            linewidth=2, zorder=5, label='验证样本')

plt.title("线性分类器在鸢尾花数据集上的决策边界 (精准版)", fontsize=16)
plt.xlabel(feature_names[0], fontsize=12)
plt.ylabel(feature_names[1], fontsize=12)

handles, labels = scatter.legend_elements()
legend_labels = [target_names[int(label.split('{')[1].split('}')[0])] for label in labels]
# 手动加入验证样本的图例
legend_handles_main, legend_labels_main = plt.gca().get_legend_handles_labels()
plt.legend(legend_handles_main, legend_labels_main + ["验证样本"], title="图例")


plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n模型在整个测试集上的准确率: {accuracy:.2f}")