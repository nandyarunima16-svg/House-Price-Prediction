import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =========================================================
# STEP 1: Load the dataset
# =========================================================
df = pd.read_excel('Housing.csv.xlsx')

print("Shape of dataset:", df.shape)
print(df.head())

# =========================================================
# STEP 2: Encode categorical columns
# Models can only work with numbers, so columns like
# 'yes'/'no' or 'furnished'/'unfurnished' need to be
# converted into numeric codes before training.
# =========================================================
categorical_columns = ['mainroad', 'guestroom', 'basement', 'hotwaterheating',
                        'airconditioning', 'prefarea', 'furnishingstatus']

for col in categorical_columns:
    df[col] = LabelEncoder().fit_transform(df[col])

# =========================================================
# STEP 3: Split data into features (X) and target (y)
# 'price' is what we are trying to predict, everything
# else is used as an input feature.
# =========================================================
X = df.drop('price', axis=1)
y = df['price']

# 80% of the data is used for training, 20% is held back
# to test how well the model generalizes to unseen data.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# =========================================================
# PLOT 1: Understand the target variable before modeling
# A histogram shows the overall shape of the price range,
# and a boxplot highlights any outliers/expensive houses.
# =========================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

sns.histplot(df['price'], kde=True, ax=axes[0], color='skyblue')
axes[0].set_title('Price Distribution')
axes[0].set_xlabel('Price')

sns.boxplot(x=df['price'], ax=axes[1], color='lightgreen')
axes[1].set_title('Price Spread & Outliers')
axes[1].set_xlabel('Price')

plt.tight_layout()
plt.savefig('price_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

# =========================================================
# STEP 4: Train multiple models and compare performance
# Trying more than one algorithm shows which type of model
# (linear vs tree-based vs distance-based) fits this data best.
# =========================================================
models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(random_state=42),
    'Random Forest': RandomForestRegressor(random_state=42, n_estimators=100),
    'KNN': KNeighborsRegressor(n_neighbors=5)
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    results.append({
        'Model': name,
        'MAE': mean_absolute_error(y_test, y_pred),   # average error in rupees
        'RMSE': rmse,                                  # penalizes large errors more
        'R2 Score': r2_score(y_test, y_pred)
    })

results_df = pd.DataFrame(results).sort_values('R2 Score', ascending=False)
print("\nModel comparison:")
print(results_df)

# =========================================================
# PLOT 2: Visualize model comparison
# Putting R2 and RMSE side by side makes it easy to see
# which model is both accurate and consistent.
# =========================================================
colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].bar(results_df['Model'], results_df['R2 Score'], color=colors)
axes[0].set_title('R2 Score by Model (higher is better)')
axes[0].set_ylim(0, 1)
axes[0].tick_params(axis='x', rotation=15)

axes[1].bar(results_df['Model'], results_df['RMSE'] / 1e6, color=colors)
axes[1].set_title('RMSE by Model in millions (lower is better)')
axes[1].tick_params(axis='x', rotation=15)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

# =========================================================
# PLOT 3: Feature importance from Random Forest
# This shows which features (area, bathrooms, location, etc.)
# influence price the most - useful talking point in interviews.
# =========================================================
rf_model = models['Random Forest']  # reuse the model already trained above

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

plt.figure(figsize=(8, 5))
plt.barh(feature_importance['Feature'], feature_importance['Importance'], color='steelblue')
plt.gca().invert_yaxis()
plt.xlabel('Importance Score')
plt.title('Feature Importance (Random Forest)')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()

# =========================================================
# PLOT 4: Actual vs Predicted price for the best model
# Points close to the red dashed line mean accurate
# predictions; points far from it are prediction errors.
# =========================================================
best_model_name = results_df.iloc[0]['Model']
y_pred_best = models[best_model_name].predict(X_test)

plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred_best, alpha=0.5, color='steelblue', edgecolors='white', s=60)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title(f'{best_model_name}: Actual vs Predicted Price')
plt.legend()
plt.tight_layout()
plt.savefig('actual_vs_predicted.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\nBest performing model: {best_model_name} (R2 = {results_df.iloc[0]['R2 Score']:.3f})")
