# 糖尿病进展预测分析 (Regression Analysis)

这是一个基于 Scikit-Learn 的回归分析项目。我们通过对糖尿病数据集进行特征工程（Feature Engineering）和正则化处理，构建了预测疾病进展的模型。

## 项目亮点
- **特征工程**：引入了 BMI 的平方项以及特征间的交互项，捕捉非线性关系。
- **正则化**：对比了 Linear Regression、Ridge (L2) 和 Lasso (L1) 模型的表现。
- **可视化**：直观展示了 Ridge 模型预测值与实际值的拟合程度。

## 结果展示
预测值与实际值的对比图如下：

![预测结果图](project2_actual_vs_predicted.png)

## 如何运行
1. 安装依赖：`pip install numpy pandas matplotlib scikit-learn`
2. 运行脚本：`python main.py`
