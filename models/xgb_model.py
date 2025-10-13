import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from xgboost import XGBRegressor
import pickle

class XGBPredictor:
    
    def __init__(self, n_estimators=800, max_depth=6, learning_rate=0.05, 
                 subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, 
                 n_jobs=4, tree_method="hist", feature_cols=None):
        """
        Initialize XGBoost predictor with configuration.
        
        Args:
            n_estimators (int): Number of boosting rounds
            max_depth (int): Maximum tree depth
            learning_rate (float): Boosting learning rate
            subsample (float): Subsample ratio of training instances
            colsample_bytree (float): Subsample ratio of columns when constructing each tree
            reg_lambda (float): L2 regularization term
            n_jobs (int): Number of parallel threads
            tree_method (str): Tree construction algorithm
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.n_jobs = n_jobs
        self.tree_method = tree_method
        
        self.model = None
        self.feature_cols = feature_cols
        self.is_fitted = False
        
    def safe_spearman(self, a, b):
        """Safe spearman correlation that falls back to pearson if spearman fails"""
        rho, _ = spearmanr(a, b)
        if np.isnan(rho):
            rho, _ = pearsonr(a, b)
        return float(rho)
    
    
    def fit(self, train_df, val_df=None, use_sentiment=True):
        """
        Train the XGBoost model.
        """
        
        # Prepare features and targets
        X_train = train_df[self.feature_cols]
        y_train = train_df["ret_t1_cc"]
        
        if val_df is not None and not val_df.empty:
            X_val = val_df[self.feature_cols]
            y_val = val_df["ret_t1_cc"]
            X_fit = pd.concat([X_train, X_val], axis=0)
            y_fit = pd.concat([y_train, y_val], axis=0)
        else:
            X_fit = X_train
            y_fit = y_train
        
        print(f"Training with {len(X_fit)} samples and {len(self.feature_cols)} features")
        print(f"Features: {self.feature_cols}")
        
        # Initialize and train model
        self.model = XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            n_jobs=self.n_jobs,
            tree_method=self.tree_method
        )
        
        print("Training XGBoost model...")
        self.model.fit(X_fit, y_fit)
        self.is_fitted = True
        
        print("Training completed!")
    
    def predict(self, test_df):
        """
        Make predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        X_test = test_df[self.feature_cols]
        
        predictions = self.model.predict(X_test)
        return predictions
    
    def evaluate(self, test_df,use_sentiment=True):
        """
        Evaluate model
        """
        y_pred_return = self.predict(test_df)
        
        # Get true values
        y_true_return = test_df["ret_t1_cc"].values

        # Convert returns to prices for evaluation in prices
        current_prices = test_df["close"].values
        y_true_prices = current_prices * (1 + y_true_return)
        y_pred_prices = current_prices * (1 + y_pred_return)
        
        # Overall metrics
        mae = mean_absolute_error(y_true_prices, y_pred_prices)
        mape = mean_absolute_percentage_error(y_true_prices, y_pred_prices) * 100
    
        # Calculate directional accuracy
        true_direction = np.sign(y_true_return)
        pred_direction = np.sign(y_pred_return)
        directional_accuracy = (true_direction == pred_direction).mean()

        
        # Model type description
        model_type = "Sentiment Included" if use_sentiment else "Sentiment Excluded"
        sentiment_count = len([c for c in self.feature_cols if c in [
            "mean_sent","std_sent","max_abs_sent","n_articles",
            "pos_rate","neg_rate","mean_sent_r3","mean_sent_r5","n_articles_r3","n_articles_r5"
        ]])
        price_count = len(self.feature_cols) - sentiment_count
        
        results = {
            "model_type": f"{model_type} XGBoost",
            "n_features": len(self.feature_cols),
            "n_sentiment_features": sentiment_count,
            "n_price_features": price_count,
            "feature_list": self.feature_cols,
            "n_train_samples": len(test_df),
            "n_prediction_days": test_df['date'].nunique(),
            "target": "Next day closing price (actual $)",
            "mae": float(mae),
            "mape_pct": float(mape),
            "directional_accuracy": float(directional_accuracy),
        }
        
        # Print results
        print(f"Model: {results['model_type']}")
        print(f"Features: {results['n_features']} total ({results['n_sentiment_features']} sentiment + {results['n_price_features']} price)")
        print(f"Feature list: {results['feature_list']}")
        print(f"Test samples: {results['n_train_samples']} | Unique prediction days: {results['n_prediction_days']}")
        print(f"Target: {results['target']}")
        print(f"Test Metrics - MAE: ${results['mae']:.2f} | MAPE: {results['mape_pct']:.4f}% | Directional Acc: {results['directional_accuracy']:.3f}")

        return results
    
    def save(self, filepath):
        """Save the trained model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        filepath = Path(filepath)
        with open(filepath.with_suffix('.pkl'), 'wb') as f:
            pickle.dump({
                'model': self.model,
            }, f)

        print(f"Model saved to {filepath.with_suffix('.pkl')}")

    def load(self, filepath):
        """Load a trained model"""
        filepath = Path(filepath)

        with open(filepath.with_suffix('.pkl'), 'rb') as f:
            data = pickle.load(f)
        
        self.model = data['model']

        print(f"Model loaded from {filepath.with_suffix('.pkl')}")
