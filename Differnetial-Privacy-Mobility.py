import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import PartialDependenceDisplay
import matplotlib.pyplot as plt
from math import radians, sin, cos, sqrt, atan2

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv('C:/Users/Saivarshini/Downloads/DPSA/cat-2/all-data_clean.csv')
n
# -----------------------------
# Feature Engineering
# -----------------------------
def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371  # Earth radius in km
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return 2 * R * atan2(sqrt(a), sqrt(1-a))

df['distance'] = df.apply(lambda row: haversine_distance(
    row['pickup_latitude'], row['pickup_longitude'],
    row['dropoff_latitude'], row['dropoff_longitude']
), axis=1)

# -----------------------------
# DP Noise Addition Function
# -----------------------------
def add_laplace_noise(series, epsilon, seed=42):
    np.random.seed(seed)
    sensitivity = series.max() - series.min()
    scale = sensitivity / epsilon
    noise = np.random.laplace(0, scale, size=len(series))
    return series + noise, noise

# -----------------------------
# Model Evaluation Function
# -----------------------------
def train_and_evaluate(X_train, X_test, y_train, y_test):
    rf = RandomForestRegressor(random_state=42)
    param_grid = {'n_estimators': [50, 100], 'max_depth': [5, 10]}
    grid = GridSearchCV(rf, param_grid, cv=3, scoring='neg_mean_absolute_error')
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)

    return {
        "model": best_model,
        "MAE": mean_absolute_error(y_test, y_pred),
        "MSE": mean_squared_error(y_test, y_pred),
        "R2": r2_score(y_test, y_pred),
        "y_pred": y_pred
    }

# -----------------------------
# Prepare Original Data Split
# -----------------------------
features = ['distance']
target = 'trip_duration'
X = df[features]
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------------
# Baseline (Non-DP) Training
# -----------------------------
baseline_result = train_and_evaluate(X_train, X_test, y_train, y_test)

# -----------------------------
# DP Experiments with Varying Epsilon
# -----------------------------
epsilons = [0.1, 0.5, 1.0, 2.0, 5.0]
results = []

for eps in epsilons:
    # Add DP noise to coordinates
    df['pickup_longitude_dp'], _ = add_laplace_noise(df['pickup_longitude'], eps)
    df['pickup_latitude_dp'], _ = add_laplace_noise(df['pickup_latitude'], eps)
    df['dropoff_longitude_dp'], _ = add_laplace_noise(df['dropoff_longitude'], eps)
    df['dropoff_latitude_dp'], _ = add_laplace_noise(df['dropoff_latitude'], eps)

    # Recompute distance with noisy coordinates
    df['distance_dp'] = df.apply(lambda row: haversine_distance(
        row['pickup_latitude_dp'], row['pickup_longitude_dp'],
        row['dropoff_latitude_dp'], row['dropoff_longitude_dp']
    ), axis=1)

    # Train/Test split on DP data
    X_dp = df[['distance_dp']]
    X_train_dp, X_test_dp, y_train_dp, y_test_dp = train_test_split(X_dp, y, test_size=0.2, random_state=42)

    # Train and evaluate DP model
    dp_result = train_and_evaluate(X_train_dp, X_test_dp, y_train_dp, y_test_dp)
    dp_result["epsilon"] = eps
    results.append(dp_result)

# -----------------------------
# Plot Performance vs Epsilon
# -----------------------------
maes = [r['MAE'] for r in results]
r2s = [r['R2'] for r in results]

plt.figure(figsize=(10, 5))
plt.semilogx(epsilons, maes, marker='o', label='MAE')
plt.semilogx(epsilons, r2s, marker='x', label='R²')
plt.xlabel("Epsilon (log scale)")
plt.ylabel("Metric Value")
plt.title("Privacy-Utility Tradeoff")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("epsilon_vs_performance.png")
plt.show()

# -----------------------------
# Prediction Comparison Plot (Best Epsilon)
# -----------------------------
best_result = max(results, key=lambda r: r["R2"])
plt.figure(figsize=(10, 5))
plt.plot(y_test.values[:100], label='Actual', color='black')
plt.plot(baseline_result['y_pred'][:100], label='Baseline Pred', color='blue')
plt.plot(best_result['y_pred'][:100], label=f'DP Pred (ϵ={best_result["epsilon"]})', color='red')
plt.title('Prediction Comparison (First 100 Samples)')
plt.xlabel('Sample')
plt.ylabel('Trip Duration')
plt.legend()
plt.tight_layout()
plt.savefig("prediction_comparison_best_dp.png")
plt.show()

# -----------------------------
# Partial Dependence Plots
# -----------------------------
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
PartialDependenceDisplay.from_estimator(baseline_result["model"], X_test, features=[0], ax=ax[0])
ax[0].set_title("PDP - Baseline")

PartialDependenceDisplay.from_estimator(best_result["model"], df[['distance_dp']].iloc[X_test.index], features=[0], ax=ax[1])
ax[1].set_title(f"PDP - DP Model (ϵ={best_result['epsilon']})")

plt.tight_layout()
plt.savefig("partial_dependence_updated.png")
plt.show()
