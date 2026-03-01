import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

class FloodPredictor:
    def __init__(self):
        self.model = None
        self.feature_columns = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC']
        
    def load_and_preprocess_data(self, file_path):
        """Load and preprocess the rainfall data"""
        # Load the data
        df = pd.read_csv('rainfall in india 1901-2015.csv')
        
        # Handle missing values
        df = df.replace('NA', np.nan)
        
        # Convert numeric columns
        numeric_cols = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC', 'ANNUAL']
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Create flood labels based on extreme rainfall events
        # Flood occurs if any monthly rainfall is in top 20% OR annual is in top 25%
        df['FLOOD_RISK'] = 0
        
        # Calculate thresholds for flood conditions
        monthly_threshold = df[self.feature_columns].quantile(0.80).mean()
        annual_threshold = df['ANNUAL'].quantile(0.75)
        
        # Label floods based on conditions
        flood_conditions = (
            (df[self.feature_columns].max(axis=1) > monthly_threshold) |
            (df['ANNUAL'] > annual_threshold)
        )
        df.loc[flood_conditions, 'FLOOD_RISK'] = 1
        
        # Drop rows with missing values in features or target
        df_clean = df.dropna(subset=self.feature_columns + ['FLOOD_RISK', 'ANNUAL'])
        
        print(f"Original dataset size: {len(df)}")
        print(f"Clean dataset size: {len(df_clean)}")
        print(f"Flood events: {df_clean['FLOOD_RISK'].sum()} ({df_clean['FLOOD_RISK'].mean()*100:.1f}%)")
        
        return df_clean
    
    def train_model(self, df):
        """Train the flood prediction model"""
        # Prepare features and target
        X = df[self.feature_columns]
        y = df['FLOOD_RISK']
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # Train Random Forest model
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
        
        self.model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\nModel Performance:")
        print(f"Accuracy: {accuracy:.3f}")
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['No Flood', 'Flood Risk']))
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"\nTop 5 Important Features:")
        print(feature_importance.head())
        
        return accuracy
    
    def predict_flood_risk(self, monthly_rainfall):
        """Predict flood risk for given monthly rainfall data"""
        if self.model is None:
            raise ValueError("Model not trained yet. Call train_model first.")
        
        # Create feature array
        features = np.array([monthly_rainfall]).reshape(1, -1)
        
        # Make prediction
        prediction = self.model.predict(features)[0]
        probability = self.model.predict_proba(features)[0][1]
        
        return prediction, probability
    
    def analyze_regional_patterns(self, df):
        """Analyze flood patterns by region"""
        print(f"\n{'='*50}")
        print("REGIONAL FLOOD RISK ANALYSIS")
        print(f"{'='*50}")
        
        regions = df['SUBDIVISION'].unique()
        
        for region in regions:
            region_data = df[df['SUBDIVISION'] == region]
            flood_rate = region_data['FLOOD_RISK'].mean() * 100
            total_years = len(region_data)
            flood_years = region_data['FLOOD_RISK'].sum()
            
            print(f"\n{region}:")
            print(f"  Years with data: {total_years}")
            print(f"  Flood risk years: {flood_years}")
            print(f"  Flood probability: {flood_rate:.1f}%")
            
            # Most flood-prone months for this region
            if flood_years > 0:
                flood_data = region_data[region_data['FLOOD_RISK'] == 1]
                monthly_avg = flood_data[self.feature_columns].mean()
                top_month = monthly_avg.idxmax()
                print(f"  Most flood-prone month: {top_month} ({monthly_avg[top_month]:.1f}mm avg)")

def main():
    # Initialize predictor
    predictor = FloodPredictor()
    
    # Load and preprocess data
    print("Loading and preprocessing rainfall data...")
    df = predictor.load_and_preprocess_data('rainfall_in_india_1901-2015.csv')
    
    # Train model
    print("\nTraining flood prediction model...")
    accuracy = predictor.train_model(df)
    
    # Analyze regional patterns
    predictor.analyze_regional_patterns(df)
    
    # Example predictions
    print(f"\n{'='*50}")
    print("EXAMPLE PREDICTIONS")
    print(f"{'='*50}")
    
    # Example 1: High rainfall scenario (potential flood)
    high_rainfall = [300, 250, 400, 350, 500, 600, 800, 750, 600, 400, 300, 200]
    pred1, prob1 = predictor.predict_flood_risk(high_rainfall)
    print(f"\nHigh rainfall scenario:")
    print(f"  Prediction: {'FLOOD RISK' if pred1 == 1 else 'No Flood'}")
    print(f"  Probability: {prob1:.3f}")
    
    # Example 2: Normal rainfall scenario
    normal_rainfall = [50, 40, 60, 80, 120, 200, 250, 220, 180, 100, 60, 30]
    pred2, prob2 = predictor.predict_flood_risk(normal_rainfall)
    print(f"\nNormal rainfall scenario:")
    print(f"  Prediction: {'FLOOD RISK' if pred2 == 1 else 'No Flood'}")
    print(f"  Probability: {prob2:.3f}")
    
    # Example 3: Extreme monsoon scenario
    monsoon_rainfall = [100, 80, 120, 150, 200, 800, 1200, 1100, 900, 200, 100, 50]
    pred3, prob3 = predictor.predict_flood_risk(monsoon_rainfall)
    print(f"\nExtreme monsoon scenario:")
    print(f"  Prediction: {'FLOOD RISK' if pred3 == 1 else 'No Flood'}")
    print(f"  Probability: {prob3:.3f}")

if __name__ == "__main__":
    main()