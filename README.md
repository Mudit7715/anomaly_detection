# Multivariate Time Series Anomaly Detection System

A comprehensive, production-ready anomaly detection solution for multivariate time series data using multiple machine learning algorithms. This project demonstrates advanced time series analysis, feature engineering, and interactive visualization capabilities.

## 🎯 Project Overview

This 5-hour data science project delivers a complete end-to-end anomaly detection system that:
- Generates synthetic multivariate time series data with embedded anomalies
- Implements multiple state-of-the-art anomaly detection algorithms
- Provides advanced feature engineering for time series data
- Creates interactive dashboards for result exploration
- Generates comprehensive documentation and performance metrics

## 🚀 Key Features

### Data Generation
- **Synthetic Time Series**: Realistic multivariate sensor data with seasonal patterns
- **Controlled Anomaly Injection**: Point, contextual, and collective anomalies
- **Multiple Sensor Types**: Temperature, pressure, humidity, and vibration sensors
- **Configurable Parameters**: Sample size, feature count, and anomaly fraction

### Anomaly Detection Algorithms
- **Isolation Forest**: Tree-based isolation method for outlier detection
- **Local Outlier Factor (LOF)**: Density-based local anomaly detection
- **COPOD**: Copula-based outlier detection for multivariate data
- **One-Class SVM**: Support vector machine for novelty detection
- **K-Nearest Neighbors**: Distance-based anomaly scoring

### Feature Engineering
- **Rolling Statistics**: Mean, standard deviation, min, max across multiple windows
- **Lag Features**: Historical values at various time intervals
- **Differential Features**: First and seasonal differences
- **Time-based Features**: Hour, day of week, weekend indicators
- **Cyclical Encoding**: Sine/cosine transformations for temporal patterns
- **Cross-feature Correlations**: Rolling correlations between similar sensors

### Interactive Dashboard
- **Real-time Visualization**: Interactive plots with Plotly
- **Model Comparison**: Side-by-side performance analysis
- **Time Range Filtering**: Customizable date range selection
- **Anomaly Score Analysis**: Distribution and timeline visualization
- **Feature Analysis**: Correlation matrices and anomaly behavior
- **Data Export**: CSV downloads for filtered data and results

## 📋 Requirements

### System Requirements
- Python 3.8 or higher
- 4GB+ RAM recommended
- 1GB free disk space

### Python Dependencies
```
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
matplotlib>=3.5.0
seaborn>=0.11.0
pyod>=1.0.0
joblib>=1.1.0
streamlit>=1.25.0
plotly>=5.15.0
scipy>=1.7.0
```

## 🛠️ Installation

1. **Clone or Download the Project**
   ```bash
   git clone <repository-url>
   cd honeywell
   ```

2. **Create Virtual Environment (Recommended)**
   ```bash
   python -m venv anomaly_detection_env
   source anomaly_detection_env/bin/activate  # On Windows: anomaly_detection_env\Scripts\activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 🎮 Usage

### Step 1: Generate Data and Train Models
Run the main anomaly detection script:
```bash
python main.py
```

This will:
- Generate 10,000 samples of synthetic multivariate time series data
- Create 8 sensor features with realistic patterns
- Inject 5% anomalies (point, contextual, and collective)
- Engineer 200+ time-based features
- Train 5 different anomaly detection models
- Generate comprehensive visualizations
- Save results to CSV files

**Expected Runtime**: 3-5 minutes

### Step 2: Launch Interactive Dashboard
Start the Streamlit dashboard:
```bash
streamlit run app.py
```

The dashboard will open in your browser (typically http://localhost:8501) with:
- Overview metrics and model performance
- Interactive time series plots with anomaly highlighting
- Anomaly score analysis and distributions
- Model comparison and performance metrics
- Feature correlation and behavior analysis
- Data export functionality

## 📊 Output Files

After running `main.py`, the following files will be generated:

1. **`anomaly_results.csv`** (5-10 MB)
   - Complete dataset with all engineered features
   - Anomaly scores and predictions from all models
   - True anomaly labels for evaluation
   - Timestamp index for temporal analysis

2. **`anomaly_detection_results.png`** (2-3 MB)
   - Comprehensive visualization dashboard
   - Time series plots with anomaly highlighting
   - Model performance comparison charts
   - Feature correlation heatmaps
   - Anomaly score distributions

3. **`anomaly_detection_report.txt`** (5-10 KB)
   - Detailed performance metrics for each model
   - Data summary and statistics
   - Feature engineering summary
   - Model evaluation results

4. **`anomaly_detector_model.pkl`** (1-2 MB)
   - Serialized trained models for future use
   - Complete detector object with all components
   - Ready for production deployment

## 📈 Performance Metrics

The system evaluates models using multiple metrics:

- **Precision**: Accuracy of anomaly predictions
- **Recall**: Coverage of true anomalies
- **F1-Score**: Harmonic mean of precision and recall
- **ROC AUC**: Area under the receiver operating characteristic curve

### Expected Performance Ranges
- **Isolation Forest**: F1 0.6-0.8, ROC AUC 0.8-0.9
- **LOF**: F1 0.5-0.7, ROC AUC 0.7-0.8
- **COPOD**: F1 0.4-0.6, ROC AUC 0.6-0.8
- **One-Class SVM**: F1 0.3-0.5, ROC AUC 0.6-0.7
- **KNN**: F1 0.4-0.6, ROC AUC 0.6-0.7

*Performance varies based on data characteristics and anomaly types*

## 🔧 Configuration

### Data Generation Parameters
Modify parameters in `main.py`:
```python
data = detector.generate_synthetic_data(
    n_samples=10000,          # Number of time points
    n_features=8,             # Number of sensor features
    anomaly_fraction=0.05,    # Fraction of anomalies (5%)
    seasonal_periods=[24, 168] # Daily and weekly patterns
)
```

### Feature Engineering Settings
Adjust window sizes and lag periods:
```python
featured_data = detector.engineer_features(
    data, 
    window_sizes=[3, 6, 12, 24]  # Rolling window sizes
)
```

### Model Configuration
Customize contamination rates and algorithm parameters:
```python
detector.train_anomaly_detectors(
    X, 
    contamination=0.05  # Expected anomaly fraction
)
```

## 🏗️ Architecture

### Project Structure
```
honeywell/
├── main.py                          # Main anomaly detection script
├── app.py                          # Streamlit interactive dashboard
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── anomaly_results.csv            # Generated: Detailed results
├── anomaly_detection_results.png   # Generated: Visualizations
├── anomaly_detection_report.txt    # Generated: Performance report
└── anomaly_detector_model.pkl     # Generated: Trained models
```

### Core Components

1. **MultivariateTSAnomalyDetector Class**
   - Data generation with controlled anomaly injection
   - Advanced feature engineering pipeline
   - Multiple algorithm training and evaluation
   - Comprehensive visualization and reporting

2. **AnomalyDetectionDashboard Class**
   - Interactive Streamlit-based web interface
   - Real-time filtering and visualization
   - Model comparison and analysis tools
   - Data export functionality

## 🧪 Algorithm Details

### Isolation Forest
- **Principle**: Isolates anomalies by random feature/value splits
- **Strengths**: Fast, effective for high-dimensional data
- **Parameters**: 200 estimators, auto sampling

### Local Outlier Factor (LOF)
- **Principle**: Compares local density to neighbors
- **Strengths**: Effective for local anomalies
- **Parameters**: 20 neighbors, auto algorithm

### COPOD (Copula-based Outlier Detection)
- **Principle**: Uses empirical copula for tail probabilities
- **Strengths**: Parameter-free, handles dependencies
- **Parameters**: Default configuration

### One-Class SVM
- **Principle**: Learns decision boundary around normal data
- **Strengths**: Robust to outliers in training
- **Parameters**: RBF kernel, auto gamma

### K-Nearest Neighbors
- **Principle**: Distance-based anomaly scoring
- **Strengths**: Simple, interpretable
- **Parameters**: 10 neighbors, largest distance method

## 📝 Customization Guide

### Adding New Algorithms
```python
# In train_anomaly_detectors method
new_model = YourAnomalyDetector(contamination=contamination)
models_config['YourModel'] = new_model
```

### Custom Feature Engineering
```python
# In engineer_features method
def custom_features(self, df):
    # Add your custom features
    df['custom_feature'] = your_calculation(df)
    return df
```

### Dashboard Customization
```python
# In app.py, modify visualization functions
def create_custom_plot(self, data):
    # Add your custom visualizations
    pass
```

## 🔍 Troubleshooting

### Common Issues

1. **Import Errors**
   ```bash
   # Ensure all packages are installed
   pip install -r requirements.txt
   
   # Update pip if needed
   pip install --upgrade pip
   ```

2. **Memory Issues**
   ```python
   # Reduce data size in main.py
   n_samples=5000  # Instead of 10000
   ```

3. **Dashboard Not Loading**
   ```bash
   # Check Streamlit installation
   streamlit --version
   
   # Restart dashboard
   streamlit run app.py --server.port 8502
   ```

4. **Slow Performance**
   ```python
   # Reduce feature engineering complexity
   window_sizes=[6, 24]  # Instead of [3, 6, 12, 24]
   ```

### Performance Optimization

1. **For Large Datasets**
   - Implement data sampling in `generate_synthetic_data`
   - Use parallel processing for feature engineering
   - Cache intermediate results

2. **For Production Use**
   - Add data validation and error handling
   - Implement model versioning
   - Add monitoring and alerting

## 📚 Technical References

### Anomaly Detection Algorithms
- Isolation Forest: Liu, F.T., Ting, K.M. and Zhou, Z.H., 2008
- LOF: Breunig, M.M., et al., 2000
- COPOD: Li, Z., et al., 2020

### Time Series Feature Engineering
- Comprehensive feature extraction for time series analysis
- Rolling statistics and lag features
- Seasonal decomposition techniques

### Evaluation Metrics
- Precision, Recall, F1-Score for imbalanced classification
- ROC AUC for ranking-based evaluation
- Time series specific evaluation approaches

## 🤝 Contributing

### Development Setup
1. Fork the repository
2. Create feature branch: `git checkout -b feature-name`
3. Install development dependencies: `pip install -r requirements-dev.txt`
4. Run tests: `pytest tests/`
5. Submit pull request

### Code Standards
- Follow PEP 8 style guidelines
- Add docstrings for all functions and classes
- Include unit tests for new functionality
- Update documentation for API changes

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙋 Support

For questions, issues, or suggestions:
- Open an issue on GitHub
- Contact the Data Science Team
- Review the documentation and examples

## 🎉 Acknowledgments

- PyOD library for anomaly detection algorithms
- Streamlit for interactive dashboard framework
- Plotly for advanced visualizations
- Scikit-learn for machine learning utilities

---

**Project Completion Time**: ~5 hours  
**Last Updated**: August 16, 2025  
**Version**: 1.0.0
