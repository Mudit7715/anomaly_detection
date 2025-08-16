#!/usr/bin/env python3
"""
Multivariate Time Series Anomaly Detection System
==================================================

A comprehensive anomaly detection solution for multivariate time series data
using multiple algorithms including Isolation Forest, LOF, and COPOD.

Author: Senior Data Scientist
Date: August 16, 2025
Project Duration: 5 Hours
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Machine Learning Libraries
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix

# PyOD Anomaly Detection Algorithms
from pyod.models.iforest import IForest
from pyod.models.lof import LOF
from pyod.models.copod import COPOD
from pyod.models.ocsvm import OCSVM
from pyod.models.knn import KNN

# Additional Libraries
import joblib
import json
from typing import Dict, List, Tuple, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MultivariateTSAnomalyDetector:
    """
    Comprehensive multivariate time series anomaly detection system.
    
    Features:
    - Synthetic data generation with controlled anomaly injection
    - Multiple anomaly detection algorithms
    - Advanced feature engineering
    - Comprehensive evaluation and visualization
    """
    
    def __init__(self, random_state: int = 42):
        """Initialize the anomaly detection system."""
        self.random_state = random_state
        np.random.seed(random_state)
        
        # Models dictionary
        self.models = {}
        self.scalers = {}
        self.feature_names = []
        self.results = {}
        
        # Data storage
        self.raw_data = None
        self.processed_data = None
        self.anomaly_labels = None
        
        logger.info("Multivariate Time Series Anomaly Detector initialized")
    
    def generate_synthetic_data(self, 
                              n_samples: int = 10000,
                              n_features: int = 8,
                              anomaly_fraction: float = 0.05,
                              seasonal_periods: List[int] = [24, 168]) -> pd.DataFrame:
        """
        Generate synthetic multivariate time series data with embedded anomalies.
        
        Args:
            n_samples: Number of time points
            n_features: Number of sensor features
            anomaly_fraction: Fraction of data points that are anomalies
            seasonal_periods: List of seasonal periods (e.g., 24 for daily, 168 for weekly)
        
        Returns:
            DataFrame with time series data and anomaly labels
        """
        logger.info(f"Generating synthetic data: {n_samples} samples, {n_features} features")
        
        # Generate time index
        start_time = datetime.now() - timedelta(hours=n_samples)
        time_index = pd.date_range(start=start_time, periods=n_samples, freq='H')
        
        # Initialize data container
        data = np.zeros((n_samples, n_features))
        
        # Generate base patterns for each feature
        for i in range(n_features):
            # Base trend
            trend = np.linspace(0, 2, n_samples) + np.random.normal(0, 0.1, n_samples)
            
            # Seasonal components
            seasonal = np.zeros(n_samples)
            for period in seasonal_periods:
                seasonal += np.sin(2 * np.pi * np.arange(n_samples) / period) * (0.5 + 0.3 * i / n_features)
                seasonal += np.cos(2 * np.pi * np.arange(n_samples) / (period * 0.7)) * (0.3 + 0.2 * i / n_features)
            
            # Random noise
            noise = np.random.normal(0, 0.2, n_samples)
            
            # Feature-specific patterns
            if i % 4 == 0:  # Temperature-like
                base_value = 20 + 5 * seasonal + trend + noise
            elif i % 4 == 1:  # Pressure-like
                base_value = 1013 + 10 * seasonal + 2 * trend + noise
            elif i % 4 == 2:  # Humidity-like
                base_value = 50 + 20 * seasonal + trend + noise
            else:  # Vibration-like
                base_value = np.abs(seasonal) + 0.5 * trend + noise
            
            data[:, i] = base_value
        
        # Create feature names
        feature_types = ['temperature', 'pressure', 'humidity', 'vibration']
        self.feature_names = [f"sensor_{i}_{feature_types[i % 4]}" for i in range(n_features)]
        
        # Generate anomalies
        n_anomalies = int(n_samples * anomaly_fraction)
        anomaly_indices = np.random.choice(n_samples, n_anomalies, replace=False)
        
        # Create anomaly labels
        anomaly_labels = np.zeros(n_samples)
        anomaly_labels[anomaly_indices] = 1
        
        # Inject different types of anomalies
        for idx in anomaly_indices:
            anomaly_type = np.random.choice(['point', 'contextual', 'collective'])
            
            if anomaly_type == 'point':
                # Point anomalies - extreme values
                feature_idx = np.random.choice(n_features)
                multiplier = np.random.choice([-1, 1]) * np.random.uniform(3, 6)
                data[idx, feature_idx] += multiplier * np.std(data[:, feature_idx])
                
            elif anomaly_type == 'contextual':
                # Contextual anomalies - values unusual for the time context
                for feature_idx in range(n_features):
                    if np.random.random() < 0.3:  # Affect 30% of features
                        shift = np.random.uniform(-2, 2) * np.std(data[:, feature_idx])
                        data[idx, feature_idx] += shift
                        
            else:  # collective
                # Collective anomalies - affect multiple consecutive points
                window_size = np.random.randint(3, 8)
                start_idx = max(0, idx - window_size // 2)
                end_idx = min(n_samples, start_idx + window_size)
                
                for i in range(start_idx, end_idx):
                    if i < n_samples:
                        feature_idx = np.random.choice(n_features)
                        multiplier = np.random.choice([-1, 1]) * np.random.uniform(2, 4)
                        data[i, feature_idx] += multiplier * np.std(data[:, feature_idx]) * 0.5
        
        # Create DataFrame
        df = pd.DataFrame(data, columns=self.feature_names, index=time_index)
        df['anomaly'] = anomaly_labels
        df['timestamp'] = time_index
        
        # Store data
        self.raw_data = df
        self.anomaly_labels = anomaly_labels
        
        logger.info(f"Synthetic data generated successfully. Anomalies: {n_anomalies}/{n_samples} ({anomaly_fraction:.1%})")
        
        return df
    
    def engineer_features(self, df: pd.DataFrame, window_sizes: List[int] = [3, 6, 12, 24]) -> pd.DataFrame:
        """
        Create advanced time-based features for anomaly detection.
        
        Args:
            df: Input DataFrame with time series data
            window_sizes: List of window sizes for rolling statistics
        
        Returns:
            DataFrame with engineered features
        """
        logger.info("Engineering time-based features...")
        
        # Make a copy to avoid modifying original data
        featured_df = df.copy()
        
        # Time-based features
        featured_df['hour'] = featured_df.index.hour
        featured_df['day_of_week'] = featured_df.index.dayofweek
        featured_df['is_weekend'] = (featured_df.index.dayofweek >= 5).astype(int)
        
        # Cyclical encoding for time features
        featured_df['hour_sin'] = np.sin(2 * np.pi * featured_df['hour'] / 24)
        featured_df['hour_cos'] = np.cos(2 * np.pi * featured_df['hour'] / 24)
        featured_df['day_sin'] = np.sin(2 * np.pi * featured_df['day_of_week'] / 7)
        featured_df['day_cos'] = np.cos(2 * np.pi * featured_df['day_of_week'] / 7)
        
        # Rolling statistics for each sensor
        for feature in self.feature_names:
            for window in window_sizes:
                # Rolling mean and std
                featured_df[f'{feature}_rolling_mean_{window}'] = featured_df[feature].rolling(
                    window=window, min_periods=1).mean()
                featured_df[f'{feature}_rolling_std_{window}'] = featured_df[feature].rolling(
                    window=window, min_periods=1).std()
                
                # Rolling min and max
                featured_df[f'{feature}_rolling_min_{window}'] = featured_df[feature].rolling(
                    window=window, min_periods=1).min()
                featured_df[f'{feature}_rolling_max_{window}'] = featured_df[feature].rolling(
                    window=window, min_periods=1).max()
                
                # Deviation from rolling mean
                featured_df[f'{feature}_deviation_{window}'] = (
                    featured_df[feature] - featured_df[f'{feature}_rolling_mean_{window}']
                ) / (featured_df[f'{feature}_rolling_std_{window}'] + 1e-8)
        
        # Lag features
        for feature in self.feature_names:
            for lag in [1, 6, 12, 24]:
                featured_df[f'{feature}_lag_{lag}'] = featured_df[feature].shift(lag)
        
        # Differential features
        for feature in self.feature_names:
            featured_df[f'{feature}_diff_1'] = featured_df[feature].diff(1)
            featured_df[f'{feature}_diff_24'] = featured_df[feature].diff(24)
        
        # Cross-feature correlations (for sensors of the same type)
        temp_sensors = [f for f in self.feature_names if 'temperature' in f]
        if len(temp_sensors) > 1:
            for i, sensor1 in enumerate(temp_sensors):
                for sensor2 in temp_sensors[i+1:]:
                    featured_df[f'corr_{sensor1}_{sensor2}'] = featured_df[sensor1].rolling(
                        window=24, min_periods=1).corr(featured_df[sensor2])
        
        # Fill NaN values
        featured_df = featured_df.fillna(method='bfill').fillna(method='ffill')
        
        self.processed_data = featured_df
        logger.info(f"Feature engineering completed. Total features: {len(featured_df.columns)}")
        
        return featured_df
    
    def prepare_data_for_modeling(self, df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
        """
        Prepare data for anomaly detection modeling.
        
        Args:
            df: DataFrame with engineered features
        
        Returns:
            Tuple of (feature_matrix, feature_names_list)
        """
        # Exclude non-feature columns
        exclude_cols = ['anomaly', 'timestamp']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        # Extract feature matrix
        X = df[feature_cols].values
        
        # Handle any remaining NaN or infinite values
        X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
        
        return X, feature_cols
    
    def train_anomaly_detectors(self, X: np.ndarray, contamination: float = 0.05):
        """
        Train multiple anomaly detection models.
        
        Args:
            X: Feature matrix
            contamination: Expected fraction of anomalies
        """
        logger.info("Training anomaly detection models...")
        
        # Scale the data
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        self.scalers['standard'] = scaler
        
        # Initialize models
        models_config = {
            'IsolationForest': IForest(
                contamination=contamination,
                random_state=self.random_state,
                n_estimators=200,
                max_samples='auto'
            ),
            'LocalOutlierFactor': LOF(
                contamination=contamination,
                n_neighbors=20,
                algorithm='auto'
            ),
            'COPOD': COPOD(contamination=contamination),
            'OneClassSVM': OCSVM(
                contamination=contamination,
                kernel='rbf',
                gamma='scale'
            ),
            'KNN': KNN(
                contamination=contamination,
                n_neighbors=10,
                method='largest'
            )
        }
        
        # Train models and get predictions
        for name, model in models_config.items():
            logger.info(f"Training {name}...")
            
            try:
                model.fit(X_scaled)
                
                # Get anomaly scores and predictions
                anomaly_scores = model.decision_function(X_scaled)
                predictions = model.predict(X_scaled)
                
                # Store results
                self.models[name] = model
                self.results[name] = {
                    'scores': anomaly_scores,
                    'predictions': predictions,
                    'threshold': model.threshold_
                }
                
                logger.info(f"{name} training completed")
                
            except Exception as e:
                logger.error(f"Error training {name}: {str(e)}")
                continue
        
        logger.info(f"Anomaly detection training completed. Models trained: {len(self.models)}")
    
    def evaluate_models(self) -> Dict:
        """
        Evaluate anomaly detection models against true labels.
        
        Returns:
            Dictionary with evaluation metrics for each model
        """
        logger.info("Evaluating anomaly detection models...")
        
        evaluation_results = {}
        
        for model_name, results in self.results.items():
            try:
                # Convert predictions (1 for normal, 0 for anomaly) to (0 for normal, 1 for anomaly)
                y_pred = (results['predictions'] == 0).astype(int)
                y_true = self.anomaly_labels.astype(int)
                
                # Calculate metrics
                from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
                
                precision = precision_score(y_true, y_pred, zero_division=0)
                recall = recall_score(y_true, y_pred, zero_division=0)
                f1 = f1_score(y_true, y_pred, zero_division=0)
                
                # ROC AUC using anomaly scores
                try:
                    # Invert scores for ROC AUC calculation (higher score = more anomalous)
                    roc_auc = roc_auc_score(y_true, -results['scores'])
                except:
                    roc_auc = 0.5
                
                evaluation_results[model_name] = {
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'roc_auc': roc_auc,
                    'n_predicted_anomalies': np.sum(y_pred),
                    'n_true_anomalies': np.sum(y_true)
                }
                
                logger.info(f"{model_name} - F1: {f1:.3f}, Precision: {precision:.3f}, Recall: {recall:.3f}")
                
            except Exception as e:
                logger.error(f"Error evaluating {model_name}: {str(e)}")
                evaluation_results[model_name] = {
                    'precision': 0, 'recall': 0, 'f1_score': 0, 'roc_auc': 0.5,
                    'n_predicted_anomalies': 0, 'n_true_anomalies': np.sum(self.anomaly_labels)
                }
        
        return evaluation_results
    
    def create_ensemble_prediction(self, weights: Optional[Dict[str, float]] = None) -> np.ndarray:
        """
        Create ensemble predictions from multiple models.
        
        Args:
            weights: Optional weights for each model
        
        Returns:
            Ensemble anomaly scores
        """
        if not self.results:
            raise ValueError("No models have been trained yet")
        
        if weights is None:
            # Equal weights
            weights = {name: 1.0 for name in self.results.keys()}
        
        # Normalize weights
        total_weight = sum(weights.values())
        weights = {k: v/total_weight for k, v in weights.items()}
        
        # Normalize scores to [0, 1] range for each model
        normalized_scores = {}
        for name, results in self.results.items():
            scores = results['scores']
            min_score, max_score = np.min(scores), np.max(scores)
            if max_score > min_score:
                normalized_scores[name] = (scores - min_score) / (max_score - min_score)
            else:
                normalized_scores[name] = np.zeros_like(scores)
        
        # Calculate weighted ensemble
        ensemble_scores = np.zeros(len(list(self.results.values())[0]['scores']))
        for name, weight in weights.items():
            if name in normalized_scores:
                ensemble_scores += weight * normalized_scores[name]
        
        return ensemble_scores
    
    def save_results(self, output_path: str = 'anomaly_results.csv'):
        """Save detailed results to CSV file."""
        logger.info(f"Saving results to {output_path}...")
        
        if self.processed_data is None:
            raise ValueError("No processed data available")
        
        # Create results DataFrame
        results_df = self.processed_data.copy()
        
        # Add model predictions and scores
        for model_name, results in self.results.items():
            results_df[f'{model_name}_score'] = results['scores']
            results_df[f'{model_name}_prediction'] = (results['predictions'] == 0).astype(int)
        
        # Add ensemble score
        if len(self.results) > 1:
            ensemble_scores = self.create_ensemble_prediction()
            results_df['ensemble_score'] = ensemble_scores
            # Create ensemble prediction using threshold
            ensemble_threshold = np.percentile(ensemble_scores, 95)  # Top 5% as anomalies
            results_df['ensemble_prediction'] = (ensemble_scores > ensemble_threshold).astype(int)
        
        # Add true labels
        results_df['true_anomaly'] = self.anomaly_labels
        
        # Save to CSV
        results_df.to_csv(output_path, index=True)
        logger.info(f"Results saved to {output_path}")
        
        return results_df
    
    def create_visualizations(self, save_plots: bool = True):
        """Create comprehensive visualizations of results."""
        logger.info("Creating visualizations...")
        
        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        fig_size = (15, 20)
        
        # Create subplots
        fig, axes = plt.subplots(5, 2, figsize=fig_size)
        fig.suptitle('Multivariate Time Series Anomaly Detection Results', fontsize=16, fontweight='bold')
        
        # 1. Time series plots with anomalies
        for i, feature in enumerate(self.feature_names[:4]):
            ax = axes[0, i//2] if i < 2 else axes[1, i-2]
            
            # Plot time series
            normal_mask = self.anomaly_labels == 0
            anomaly_mask = self.anomaly_labels == 1
            
            ax.plot(self.raw_data.index[normal_mask], 
                   self.raw_data[feature][normal_mask], 
                   'b-', alpha=0.7, label='Normal', linewidth=0.8)
            ax.scatter(self.raw_data.index[anomaly_mask], 
                      self.raw_data[feature][anomaly_mask], 
                      c='red', s=20, alpha=0.8, label='True Anomalies', zorder=5)
            
            ax.set_title(f'{feature.replace("_", " ").title()}')
            ax.set_xlabel('Time')
            ax.set_ylabel('Value')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # 2. Model performance comparison
        if hasattr(self, 'evaluation_results'):
            metrics = ['precision', 'recall', 'f1_score', 'roc_auc']
            model_names = list(self.evaluation_results.keys())
            
            for i, metric in enumerate(metrics):
                ax = axes[2, i//2] if i < 2 else axes[3, i-2]
                values = [self.evaluation_results[model][metric] for model in model_names]
                
                bars = ax.bar(model_names, values, alpha=0.7, 
                             color=plt.cm.viridis(np.linspace(0, 1, len(model_names))))
                ax.set_title(f'{metric.replace("_", " ").title()}')
                ax.set_ylabel(metric.replace("_", " ").title())
                ax.tick_params(axis='x', rotation=45)
                
                # Add value labels on bars
                for bar, value in zip(bars, values):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 3. Anomaly score distributions
        ax = axes[4, 0]
        if self.results:
            for i, (model_name, results) in enumerate(list(self.results.items())[:3]):
                ax.hist(results['scores'], bins=50, alpha=0.6, 
                       label=f'{model_name}', density=True)
            ax.set_title('Anomaly Score Distributions')
            ax.set_xlabel('Anomaly Score')
            ax.set_ylabel('Density')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # 4. Feature correlation heatmap
        ax = axes[4, 1]
        if len(self.feature_names) > 1:
            corr_matrix = self.raw_data[self.feature_names].corr()
            im = ax.imshow(corr_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
            ax.set_xticks(range(len(self.feature_names)))
            ax.set_yticks(range(len(self.feature_names)))
            ax.set_xticklabels([f.split('_')[1] for f in self.feature_names], rotation=45)
            ax.set_yticklabels([f.split('_')[1] for f in self.feature_names])
            ax.set_title('Feature Correlation Matrix')
            
            # Add colorbar
            cbar = plt.colorbar(im, ax=ax, shrink=0.8)
            cbar.set_label('Correlation Coefficient')
        
        plt.tight_layout()
        
        if save_plots:
            plt.savefig('anomaly_detection_results.png', dpi=300, bbox_inches='tight')
            logger.info("Visualizations saved to anomaly_detection_results.png")
        
        plt.show()
    
    def generate_report(self) -> str:
        """Generate a comprehensive text report."""
        report = []
        report.append("=" * 80)
        report.append("MULTIVARIATE TIME SERIES ANOMALY DETECTION REPORT")
        report.append("=" * 80)
        report.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Data Summary
        report.append("DATA SUMMARY")
        report.append("-" * 40)
        if self.raw_data is not None:
            report.append(f"• Total samples: {len(self.raw_data):,}")
            report.append(f"• Number of features: {len(self.feature_names)}")
            report.append(f"• Time range: {self.raw_data.index.min()} to {self.raw_data.index.max()}")
            report.append(f"• True anomalies: {int(np.sum(self.anomaly_labels)):,} ({np.mean(self.anomaly_labels):.1%})")
        report.append("")
        
        # Model Performance
        if hasattr(self, 'evaluation_results'):
            report.append("MODEL PERFORMANCE")
            report.append("-" * 40)
            for model_name, metrics in self.evaluation_results.items():
                report.append(f"• {model_name}:")
                report.append(f"  - Precision: {metrics['precision']:.3f}")
                report.append(f"  - Recall: {metrics['recall']:.3f}")
                report.append(f"  - F1-Score: {metrics['f1_score']:.3f}")
                report.append(f"  - ROC AUC: {metrics['roc_auc']:.3f}")
                report.append(f"  - Detected anomalies: {metrics['n_predicted_anomalies']:,}")
                report.append("")
        
        # Feature Engineering Summary
        if self.processed_data is not None:
            report.append("FEATURE ENGINEERING")
            report.append("-" * 40)
            report.append(f"• Original features: {len(self.feature_names)}")
            report.append(f"• Engineered features: {len(self.processed_data.columns) - len(self.feature_names) - 2}")
            report.append(f"• Total features for modeling: {len(self.processed_data.columns) - 2}")
            report.append("• Feature types:")
            report.append("  - Rolling statistics (mean, std, min, max)")
            report.append("  - Lag features (1, 6, 12, 24 hours)")
            report.append("  - Differential features")
            report.append("  - Time-based features (hour, day, weekend)")
            report.append("  - Cyclical encoding")
            report.append("")
        
        report.append("=" * 80)
        
        report_text = "\n".join(report)
        
        # Save report
        with open('anomaly_detection_report.txt', 'w') as f:
            f.write(report_text)
        
        logger.info("Report saved to anomaly_detection_report.txt")
        return report_text


def main():
    """Main execution function."""
    logger.info("Starting Multivariate Time Series Anomaly Detection System")
    
    # Initialize detector
    detector = MultivariateTSAnomalyDetector(random_state=42)
    
    # Step 1: Generate synthetic data
    logger.info("Step 1: Generating synthetic multivariate time series data...")
    data = detector.generate_synthetic_data(
        n_samples=10000,
        n_features=8,
        anomaly_fraction=0.05,
        seasonal_periods=[24, 168]  # Daily and weekly patterns
    )
    
    # Step 2: Feature engineering
    logger.info("Step 2: Engineering time-based features...")
    featured_data = detector.engineer_features(data, window_sizes=[3, 6, 12, 24])
    
    # Step 3: Prepare data for modeling
    logger.info("Step 3: Preparing data for anomaly detection modeling...")
    X, feature_names = detector.prepare_data_for_modeling(featured_data)
    
    # Step 4: Train anomaly detection models
    logger.info("Step 4: Training multiple anomaly detection models...")
    detector.train_anomaly_detectors(X, contamination=0.05)
    
    # Step 5: Evaluate models
    logger.info("Step 5: Evaluating model performance...")
    detector.evaluation_results = detector.evaluate_models()
    
    # Step 6: Save results
    logger.info("Step 6: Saving detailed results...")
    results_df = detector.save_results('anomaly_results.csv')
    
    # Step 7: Create visualizations
    logger.info("Step 7: Creating comprehensive visualizations...")
    detector.create_visualizations(save_plots=True)
    
    # Step 8: Generate report
    logger.info("Step 8: Generating final report...")
    report = detector.generate_report()
    
    # Save model for future use
    logger.info("Saving trained models...")
    joblib.dump(detector, 'anomaly_detector_model.pkl')
    
    logger.info("Anomaly detection analysis completed successfully!")
    print("\n" + "="*80)
    print("ANALYSIS COMPLETED!")
    print("="*80)
    print("Generated files:")
    print("• anomaly_results.csv - Detailed results with scores and predictions")
    print("• anomaly_detection_results.png - Comprehensive visualizations")
    print("• anomaly_detection_report.txt - Performance report")
    print("• anomaly_detector_model.pkl - Trained models for future use")
    print("="*80)
    
    return detector


if __name__ == "__main__":
    detector = main()
