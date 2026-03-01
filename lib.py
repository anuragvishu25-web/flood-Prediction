import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load the dataset
df = pd.read_csv('rainfall in india 1901-2015.csv')
df = df.replace('NA', np.nan)
df_clean = df.dropna()
def calculate_flood_risk(row):
    """
    Calculate flood risk based on rainfall patterns
    Higher scores indicate higher flood risk
    """
    risk_score = 0
    
    # 1. Annual Rainfall Factor (0-30 points)
    if row['ANNUAL'] > 3000:
        risk_score += 30
    elif row['ANNUAL'] > 2000:
        risk_score += 25
    elif row['ANNUAL'] > 1500:
        risk_score += 20
    elif row['ANNUAL'] > 1000:
        risk_score += 15
    elif row['ANNUAL'] > 500:
        risk_score += 10
    else:
        risk_score += 5
    
    # 2. Monsoon Concentration Factor (Jun-Sep rainfall as % of annual) (0-25 points)
    monsoon_percentage = (row['Jun-Sep'] / row['ANNUAL']) * 100 if row['ANNUAL'] > 0 else 0
    if monsoon_percentage > 80:
        risk_score += 25
    elif monsoon_percentage > 70:
        risk_score += 20
    elif monsoon_percentage > 60:
        risk_score += 15
    elif monsoon_percentage > 50:
        risk_score += 10
    else:
        risk_score += 5
    
    # 3. Peak Monsoon Intensity (0-20 points)
    monsoon_months = ['JUN', 'JUL', 'AUG', 'SEP']
    peak_monsoon = max([row[month] for month in monsoon_months])
    if peak_monsoon > 600:
        risk_score += 20
    elif peak_monsoon > 400:
        risk_score += 15
    elif peak_monsoon > 300:
        risk_score += 10
    elif peak_monsoon > 200:
        risk_score += 5
    else:
        risk_score += 2
    
    # 4. Pre-Monsoon Factor (Mar-May rainfall) (0-15 points)
    if row['Mar-May'] > 500:
        risk_score += 15
    elif row['Mar-May'] > 300:
        risk_score += 12
    elif row['Mar-May'] > 200:
        risk_score += 8
    elif row['Mar-May'] > 100:
        risk_score += 5
    else:
        risk_score += 2
    
    # 5. Post-Monsoon Factor (Oct-Dec rainfall) (0-10 points)
    if row['Oct-Dec'] > 300:
        risk_score += 10
    elif row['Oct-Dec'] > 200:
        risk_score += 8
    elif row['Oct-Dec'] > 100:
        risk_score += 5
    else:
        risk_score += 2
    
    return min(risk_score, 100)  # Cap at 100

# Calculate flood risk for each district
df['FLOOD_RISK_SCORE'] = df.apply(calculate_flood_risk, axis=1)

print("Flood Risk Analysis Complete!")
print(f"Total districts analyzed: {len(df)}")
print("\nFirst 5 rows:")
print(df.head())

# Prepare features and target
# Select only numerical columns for features (excluding the target)
numerical_features = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 
                     'OCT', 'NOV', 'DEC', 'ANNUAL', 'Jan-Feb', 'Mar-May', 'Jun-Sep', 'Oct-Dec']

# Handle categorical column 'SUBDIVISION'
df_encoded = df.copy()
label_encoder = LabelEncoder()
df_encoded['SUBDIVISION_ENCODED'] = label_encoder.fit_transform(df['SUBDIVISION'])

# Prepare final feature set
feature_columns = numerical_features + ['SUBDIVISION_ENCODED']
X = df_encoded[feature_columns].values
y = df_encoded['FLOOD_RISK_SCORE'].values

print(f"\nFeature matrix shape: {X.shape}")
print(f"Target vector shape: {y.shape}")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")

# Scale the features for better performance
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train the multiple linear regression model
ml = LinearRegression()
ml.fit(X_train_scaled, y_train)

# Make predictions
y_pred = ml.predict(X_test_scaled)

print("\nPredictions vs Actual:")
for i in range(min(10, len(y_pred))):
    print(f"Predicted: {y_pred[i]:.2f}, Actual: {y_test[i]}")

# Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n" + "="*50)
print("MODEL EVALUATION RESULTS")
print("="*50)
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R-squared Score: {r2:.4f}")
print("="*50)

# Feature importance (coefficients)
feature_importance = pd.DataFrame({
    'Feature': feature_columns,
    'Coefficient': ml.coef_
}).sort_values('Coefficient', key=abs, ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10))

# Visualization
plt.figure(figsize=(15, 5))

# Plot 1: Actual vs Predicted
plt.subplot(1, 3, 1)
plt.scatter(y_test, y_pred, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Flood Risk Score')
plt.ylabel('Predicted Flood Risk Score')
plt.title('Actual vs Predicted Flood Risk')

# Plot 2: Residuals
plt.subplot(1, 3, 2)
residuals = y_test - y_pred
plt.scatter(y_pred, residuals, alpha=0.6)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.title('Residual Plot')

# Plot 3: Feature Importance
plt.subplot(1, 3, 3)
top_features = feature_importance.head(8)
plt.barh(top_features['Feature'], top_features['Coefficient'])
plt.xlabel('Coefficient Value')
plt.title('Top Feature Importance')
plt.tight_layout()

plt.show()

# Make prediction for a new sample (example)
print("\nExample Prediction for New Data:")
new_sample = X_test_scaled[0:1]  # Take first test sample
prediction = ml.predict(new_sample)[0]
print(f"Predicted Flood Risk Score: {prediction:.2f}")
print(f"Actual Flood Risk Score: {y_test[0]}")