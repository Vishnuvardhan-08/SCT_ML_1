# ============================================================
# TASK 01 - House Price Prediction using Linear Regression
# SkillCraft Technology - Data Science Internship
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("  TASK 01: House Price Prediction - Linear Regression")
print("=" * 60)

# ============================================================
# STEP 1: Load Dataset
# ============================================================
df = pd.read_csv("train.csv")
print(f"\n✅ Dataset loaded! Shape: {df.shape}")

# ============================================================
# STEP 2: Select Features
# GrLivArea   = Above ground living area (square footage)
# BedroomAbvGr = Number of bedrooms
# FullBath     = Number of full bathrooms
# SalePrice    = Target: house price
# ============================================================

feature_cols = ['GrLivArea', 'BedroomAbvGr', 'FullBath']
target_col   = 'SalePrice'

print(f"\n✅ Features used: {feature_cols}")
print(f"✅ Target       : {target_col}")

# ============================================================
# STEP 3: Clean Data
# ============================================================
data = df[feature_cols + [target_col]].dropna()
print(f"\n✅ Clean data shape: {data.shape}")
print(f"\n📊 Feature Overview:")
print(data[feature_cols].describe())
print(f"\n📊 Target Overview:")
print(data[[target_col]].describe())

# ============================================================
# STEP 4: Train/Test Split
# ============================================================
X = data[feature_cols]
y = data[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n📂 Training samples : {X_train.shape[0]}")
print(f"📂 Testing samples  : {X_test.shape[0]}")

# ============================================================
# STEP 5: Scale Features
# ============================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ============================================================
# STEP 6: Train Linear Regression Model
# ============================================================
model = LinearRegression()
model.fit(X_train_scaled, y_train)
print("\n✅ Model trained successfully!")

# ============================================================
# STEP 7: Evaluate
# ============================================================
y_pred = model.predict(X_test_scaled)

mae  = mean_absolute_error(y_test, y_pred)
mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2   = r2_score(y_test, y_pred)

print("\n📈 MODEL PERFORMANCE:")
print("-" * 40)
print(f"  MAE  (Mean Absolute Error)  : ${mae:,.2f}")
print(f"  MSE  (Mean Squared Error)   : {mse:,.2f}")
print(f"  RMSE (Root MSE)             : ${rmse:,.2f}")
print(f"  R²   Score                  : {r2:.4f}  ({r2*100:.2f}% variance explained)")

print("\n📊 MODEL COEFFICIENTS:")
print("-" * 40)
for feat, coef in zip(feature_cols, model.coef_):
    print(f"  {feat:20s}: {coef:.4f}")
print(f"  {'Intercept':20s}: {model.intercept_:.4f}")

# ============================================================
# STEP 8: Visualizations
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Task 01: House Price Prediction - Linear Regression\nSkillCraft Technology',
             fontsize=14, fontweight='bold')

# Plot 1: Actual vs Predicted
axes[0, 0].scatter(y_test, y_pred, alpha=0.5, color='steelblue', edgecolors='k', linewidths=0.3)
axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
axes[0, 0].set_xlabel('Actual Price ($)')
axes[0, 0].set_ylabel('Predicted Price ($)')
axes[0, 0].set_title('Actual vs Predicted Prices')
axes[0, 0].legend()

# Plot 2: Residuals
residuals = y_test - y_pred
axes[0, 1].scatter(y_pred, residuals, alpha=0.5, color='coral', edgecolors='k', linewidths=0.3)
axes[0, 1].axhline(y=0, color='black', linestyle='--', lw=2)
axes[0, 1].set_xlabel('Predicted Price ($)')
axes[0, 1].set_ylabel('Residuals ($)')
axes[0, 1].set_title('Residual Plot')

# Plot 3: Distribution of Sale Prices
axes[1, 0].hist(y, bins=40, color='mediumseagreen', edgecolor='black', alpha=0.7)
axes[1, 0].set_xlabel('Sale Price ($)')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].set_title('Distribution of House Sale Prices')

# Plot 4: Feature Coefficients
colors = ['steelblue' if c > 0 else 'coral' for c in model.coef_]
bars = axes[1, 1].bar(feature_cols, model.coef_, color=colors, edgecolor='black')
axes[1, 1].set_xlabel('Features')
axes[1, 1].set_ylabel('Coefficient Value')
axes[1, 1].set_title('Feature Impact on House Price')
axes[1, 1].axhline(y=0, color='black', lw=0.5)
for bar, val in zip(bars, model.coef_):
    axes[1, 1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('task01_results.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✅ Chart saved as 'task01_results.png'")

# ============================================================
# STEP 9: Sample Prediction
# ============================================================
print("\n🏠 SAMPLE PREDICTION:")
print("-" * 40)
sample = pd.DataFrame({
    'GrLivArea':    [2000],   # 2000 sq ft
    'BedroomAbvGr': [3],      # 3 bedrooms
    'FullBath':     [2],      # 2 bathrooms
})
sample_scaled = scaler.transform(sample)
predicted = model.predict(sample_scaled)[0]
print(f"  House: 2000 sqft | 3 bedrooms | 2 bathrooms")
print(f"  Predicted Price : ${predicted:,.2f}")

print("\n" + "=" * 60)
print("  ✅ TASK 01 COMPLETE! Ready for submission.")
print("=" * 60)
