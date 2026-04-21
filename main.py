import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score

# 1. 加载数据
diabetes = load_diabetes()
X = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
y = diabetes.target

# 2. 特征工程
X['bmi_squared'] = X['bmi'] ** 2
X['age_bmi_interaction'] = X['age'] * X['bmi']
X['bp_s6_interaction'] = X['bp'] * X['s6']
print("Feature engineering 完成， 新特征已添加")

# 3. 拆分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. 正则化模型
models = {
    "Linear Regression": LinearRegression(),
    "Ridge(L2)": Ridge(alpha=1.0),
    "Lasso(L1)": Lasso(alpha=0.1)
}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    print(f"\n=== {name} ===")
    print(f"RMSE: {rmse:.2f} | R²: {r2:.4f}")

# 5. 可视化
ridge = Ridge(alpha=1.0).fit(X_train_scaled, y_train)
y_pred_ridge = ridge.predict(X_test_scaled)

plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred_ridge, alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Disease Progression')
plt.ylabel('Predicted Disease Progression')
plt.title('Project 2: Actual vs Predicted (Ridge with Feature Engineering)')
plt.savefig('project2_actual_vs_predicted.png', dpi=200, bbox_inches='tight')
print("\n可视化图片已保存为 project2_actual_vs_predicted.png")
plt.show()