#!/usr/bin/env python3
"""
Interactive Anomaly Detection Dashboard
======================================

Streamlit-based interactive dashboard for exploring multivariate time series
anomaly detection results with real-time visualization and analysis capabilities.

Author: Senior Data Scientist
Date: August 16, 2025
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Anomaly Detection Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main {
        padding-top: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stAlert {
        margin-top: 1rem;
    }
    h1 {
        color: #1f77b4;
        border-bottom: 2px solid #1f77b4;
        padding-bottom: 0.5rem;
    }
    h2 {
        color: #ff7f0e;
        margin-top: 2rem;
    }
    .stSelectbox label {
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

class AnomalyDetectionDashboard:
    """Interactive dashboard for anomaly detection results exploration."""
    
    def __init__(self):
        """Initialize the dashboard."""
        self.data = None
        self.detector = None
        self.load_data()
    
    def load_data(self):
        """Load anomaly detection results and trained models."""
        try:
            # Try to load existing results
            if os.path.exists('anomaly_results.csv'):
                self.data = pd.read_csv('anomaly_results.csv', index_col=0, parse_dates=True)
                st.success("✅ Anomaly detection results loaded successfully!")
            else:
                st.warning("⚠️ No results file found. Please run main.py first to generate data.")
                return
            
            # Try to load trained model
            if os.path.exists('anomaly_detector_model.pkl'):
                self.detector = joblib.load('anomaly_detector_model.pkl')
                st.success("✅ Trained models loaded successfully!")
            else:
                st.warning("⚠️ No trained model found. Some features may be limited.")
                
        except Exception as e:
            st.error(f"❌ Error loading data: {str(e)}")
    
    def create_sidebar(self):
        """Create the sidebar with controls and filters."""
        st.sidebar.header("🔧 Dashboard Controls")
        
        if self.data is None:
            st.sidebar.error("No data available. Run main.py first.")
            return {}
        
        # Time range selection
        st.sidebar.subheader("📅 Time Range")
        date_range = st.sidebar.date_input(
            "Select Date Range",
            value=(self.data.index.min().date(), self.data.index.max().date()),
            min_value=self.data.index.min().date(),
            max_value=self.data.index.max().date()
        )
        
        # Feature selection
        st.sidebar.subheader("📊 Feature Selection")
        sensor_columns = [col for col in self.data.columns if col.startswith('sensor_')]
        selected_features = st.sidebar.multiselect(
            "Select Features to Display",
            sensor_columns,
            default=sensor_columns[:4] if len(sensor_columns) > 4 else sensor_columns
        )
        
        # Model selection
        st.sidebar.subheader("🤖 Model Selection")
        model_columns = [col for col in self.data.columns if col.endswith('_prediction')]
        model_names = [col.replace('_prediction', '') for col in model_columns]
        
        selected_model = st.sidebar.selectbox(
            "Select Anomaly Detection Model",
            model_names,
            index=0 if model_names else None
        )
        
        # Anomaly threshold
        st.sidebar.subheader("⚙️ Detection Settings")
        if selected_model and f"{selected_model}_score" in self.data.columns:
            score_column = f"{selected_model}_score"
            min_score = float(self.data[score_column].min())
            max_score = float(self.data[score_column].max())
            
            anomaly_threshold = st.sidebar.slider(
                "Anomaly Score Threshold",
                min_value=min_score,
                max_value=max_score,
                value=float(np.percentile(self.data[score_column], 95)),
                step=(max_score - min_score) / 100
            )
        else:
            anomaly_threshold = 0.5
        
        # Display options
        st.sidebar.subheader("🎨 Display Options")
        show_true_anomalies = st.sidebar.checkbox("Show True Anomalies", value=True)
        show_predicted_anomalies = st.sidebar.checkbox("Show Predicted Anomalies", value=True)
        plot_height = st.sidebar.slider("Plot Height", 300, 800, 400)
        
        return {
            'date_range': date_range,
            'selected_features': selected_features,
            'selected_model': selected_model,
            'anomaly_threshold': anomaly_threshold,
            'show_true_anomalies': show_true_anomalies,
            'show_predicted_anomalies': show_predicted_anomalies,
            'plot_height': plot_height
        }
    
    def filter_data_by_date(self, date_range):
        """Filter data by the selected date range."""
        if len(date_range) == 2:
            start_date = pd.Timestamp(date_range[0])
            end_date = pd.Timestamp(date_range[1]) + pd.Timedelta(days=1)
            return self.data[(self.data.index >= start_date) & (self.data.index < end_date)]
        return self.data
    
    def create_overview_metrics(self, filtered_data, selected_model):
        """Create overview metrics display."""
        st.header("📈 Overview Metrics")
        
        if filtered_data is None or len(filtered_data) == 0:
            st.warning("No data available for the selected time range.")
            return
        
        col1, col2, col3, col4 = st.columns(4)
        
        # Total data points
        with col1:
            st.metric(
                label="Total Data Points",
                value=f"{len(filtered_data):,}",
                delta=None
            )
        
        # True anomalies
        with col2:
            if 'true_anomaly' in filtered_data.columns:
                true_anomalies = int(filtered_data['true_anomaly'].sum())
                anomaly_rate = (true_anomalies / len(filtered_data)) * 100
                st.metric(
                    label="True Anomalies",
                    value=f"{true_anomalies:,}",
                    delta=f"{anomaly_rate:.1f}%"
                )
            else:
                st.metric(label="True Anomalies", value="N/A")
        
        # Predicted anomalies
        with col3:
            if selected_model and f"{selected_model}_prediction" in filtered_data.columns:
                pred_anomalies = int(filtered_data[f"{selected_model}_prediction"].sum())
                pred_rate = (pred_anomalies / len(filtered_data)) * 100
                st.metric(
                    label="Predicted Anomalies",
                    value=f"{pred_anomalies:,}",
                    delta=f"{pred_rate:.1f}%"
                )
            else:
                st.metric(label="Predicted Anomalies", value="N/A")
        
        # Model performance
        with col4:
            if (selected_model and 
                f"{selected_model}_prediction" in filtered_data.columns and 
                'true_anomaly' in filtered_data.columns):
                
                y_true = filtered_data['true_anomaly'].astype(int)
                y_pred = filtered_data[f"{selected_model}_prediction"].astype(int)
                
                try:
                    from sklearn.metrics import f1_score
                    f1 = f1_score(y_true, y_pred, zero_division=0)
                    st.metric(
                        label="F1 Score",
                        value=f"{f1:.3f}",
                        delta=None
                    )
                except:
                    st.metric(label="F1 Score", value="N/A")
            else:
                st.metric(label="F1 Score", value="N/A")
    
    def create_time_series_plot(self, filtered_data, settings):
        """Create interactive time series plots."""
        st.header("📊 Time Series Analysis")
        
        if not settings['selected_features']:
            st.warning("Please select at least one feature to display.")
            return
        
        # Create subplots
        n_features = len(settings['selected_features'])
        fig = make_subplots(
            rows=n_features,
            cols=1,
            subplot_titles=[f.replace('_', ' ').title() for f in settings['selected_features']],
            shared_xaxes=True,
            vertical_spacing=0.05
        )
        
        colors = px.colors.qualitative.Set1
        
        for i, feature in enumerate(settings['selected_features']):
            row_idx = i + 1
            
            # Plot normal data
            normal_mask = filtered_data['true_anomaly'] == 0
            fig.add_trace(
                go.Scatter(
                    x=filtered_data.index[normal_mask],
                    y=filtered_data[feature][normal_mask],
                    mode='lines',
                    name=f'{feature} (Normal)',
                    line=dict(color=colors[i % len(colors)], width=1),
                    showlegend=(i == 0),
                    legendgroup='normal'
                ),
                row=row_idx, col=1
            )
            
            # Plot true anomalies
            if settings['show_true_anomalies'] and 'true_anomaly' in filtered_data.columns:
                anomaly_mask = filtered_data['true_anomaly'] == 1
                if anomaly_mask.any():
                    fig.add_trace(
                        go.Scatter(
                            x=filtered_data.index[anomaly_mask],
                            y=filtered_data[feature][anomaly_mask],
                            mode='markers',
                            name='True Anomalies',
                            marker=dict(color='red', size=6, symbol='circle'),
                            showlegend=(i == 0),
                            legendgroup='true_anomalies'
                        ),
                        row=row_idx, col=1
                    )
            
            # Plot predicted anomalies
            if (settings['show_predicted_anomalies'] and 
                settings['selected_model'] and 
                f"{settings['selected_model']}_prediction" in filtered_data.columns):
                
                pred_mask = filtered_data[f"{settings['selected_model']}_prediction"] == 1
                if pred_mask.any():
                    fig.add_trace(
                        go.Scatter(
                            x=filtered_data.index[pred_mask],
                            y=filtered_data[feature][pred_mask],
                            mode='markers',
                            name='Predicted Anomalies',
                            marker=dict(color='orange', size=4, symbol='x'),
                            showlegend=(i == 0),
                            legendgroup='pred_anomalies'
                        ),
                        row=row_idx, col=1
                    )
        
        # Update layout
        fig.update_layout(
            height=settings['plot_height'] * n_features,
            title_text="Multivariate Time Series with Anomaly Detection",
            title_x=0.5,
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )
        
        fig.update_xaxes(title_text="Time", row=n_features, col=1)
        
        st.plotly_chart(fig, use_container_width=True)
    
    def create_anomaly_score_analysis(self, filtered_data, settings):
        """Create anomaly score analysis."""
        st.header("🎯 Anomaly Score Analysis")
        
        if not settings['selected_model']:
            st.warning("Please select a model to analyze anomaly scores.")
            return
        
        score_column = f"{settings['selected_model']}_score"
        if score_column not in filtered_data.columns:
            st.warning(f"Anomaly scores not available for {settings['selected_model']}.")
            return
        
        col1, col2 = st.columns(2)
        
        # Score distribution
        with col1:
            st.subheader("Score Distribution")
            
            fig = go.Figure()
            
            # All scores
            fig.add_trace(go.Histogram(
                x=filtered_data[score_column],
                nbinsx=50,
                name='All Scores',
                opacity=0.7,
                marker_color='lightblue'
            ))
            
            # Anomaly scores
            if 'true_anomaly' in filtered_data.columns:
                anomaly_scores = filtered_data[filtered_data['true_anomaly'] == 1][score_column]
                if len(anomaly_scores) > 0:
                    fig.add_trace(go.Histogram(
                        x=anomaly_scores,
                        nbinsx=30,
                        name='True Anomaly Scores',
                        opacity=0.8,
                        marker_color='red'
                    ))
            
            # Add threshold line
            fig.add_vline(
                x=settings['anomaly_threshold'],
                line_dash="dash",
                line_color="green",
                annotation_text=f"Threshold: {settings['anomaly_threshold']:.3f}"
            )
            
            fig.update_layout(
                title="Anomaly Score Distribution",
                xaxis_title="Anomaly Score",
                yaxis_title="Frequency",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        # Score timeline
        with col2:
            st.subheader("Score Timeline")
            
            fig = go.Figure()
            
            # Score line
            fig.add_trace(go.Scatter(
                x=filtered_data.index,
                y=filtered_data[score_column],
                mode='lines',
                name='Anomaly Score',
                line=dict(color='blue', width=1)
            ))
            
            # Threshold line
            fig.add_hline(
                y=settings['anomaly_threshold'],
                line_dash="dash",
                line_color="green",
                annotation_text="Threshold"
            )
            
            # Mark true anomalies
            if 'true_anomaly' in filtered_data.columns:
                anomaly_mask = filtered_data['true_anomaly'] == 1
                if anomaly_mask.any():
                    fig.add_trace(go.Scatter(
                        x=filtered_data.index[anomaly_mask],
                        y=filtered_data[score_column][anomaly_mask],
                        mode='markers',
                        name='True Anomalies',
                        marker=dict(color='red', size=6)
                    ))
            
            fig.update_layout(
                title="Anomaly Scores Over Time",
                xaxis_title="Time",
                yaxis_title="Anomaly Score",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    def create_model_comparison(self, filtered_data):
        """Create model comparison analysis."""
        st.header("🔍 Model Comparison")
        
        # Find all model columns
        model_columns = [col for col in filtered_data.columns if col.endswith('_prediction')]
        model_names = [col.replace('_prediction', '') for col in model_columns]
        
        if len(model_names) < 2:
            st.warning("Need at least 2 models for comparison.")
            return
        
        # Calculate performance metrics
        if 'true_anomaly' in filtered_data.columns:
            metrics_data = []
            
            for model in model_names:
                pred_col = f"{model}_prediction"
                if pred_col in filtered_data.columns:
                    try:
                        from sklearn.metrics import precision_score, recall_score, f1_score
                        
                        y_true = filtered_data['true_anomaly'].astype(int)
                        y_pred = filtered_data[pred_col].astype(int)
                        
                        precision = precision_score(y_true, y_pred, zero_division=0)
                        recall = recall_score(y_true, y_pred, zero_division=0)
                        f1 = f1_score(y_true, y_pred, zero_division=0)
                        
                        metrics_data.append({
                            'Model': model,
                            'Precision': precision,
                            'Recall': recall,
                            'F1-Score': f1,
                            'Predicted Anomalies': int(y_pred.sum())
                        })
                    except Exception as e:
                        st.warning(f"Error calculating metrics for {model}: {str(e)}")
            
            if metrics_data:
                metrics_df = pd.DataFrame(metrics_data)
                
                col1, col2 = st.columns(2)
                
                # Metrics table
                with col1:
                    st.subheader("Performance Metrics")
                    st.dataframe(
                        metrics_df.style.format({
                            'Precision': '{:.3f}',
                            'Recall': '{:.3f}',
                            'F1-Score': '{:.3f}'
                        }),
                        use_container_width=True
                    )
                
                # Metrics visualization
                with col2:
                    st.subheader("Performance Comparison")
                    
                    metrics_long = metrics_df.melt(
                        id_vars=['Model'],
                        value_vars=['Precision', 'Recall', 'F1-Score'],
                        var_name='Metric',
                        value_name='Score'
                    )
                    
                    fig = px.bar(
                        metrics_long,
                        x='Model',
                        y='Score',
                        color='Metric',
                        barmode='group',
                        title="Model Performance Comparison",
                        height=400
                    )
                    
                    fig.update_layout(
                        xaxis_title="Model",
                        yaxis_title="Score",
                        yaxis=dict(range=[0, 1])
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
    
    def create_feature_analysis(self, filtered_data, settings):
        """Create feature importance and correlation analysis."""
        st.header("🔬 Feature Analysis")
        
        sensor_columns = [col for col in filtered_data.columns if col.startswith('sensor_')]
        
        if len(sensor_columns) < 2:
            st.warning("Need at least 2 sensor features for analysis.")
            return
        
        col1, col2 = st.columns(2)
        
        # Correlation matrix
        with col1:
            st.subheader("Feature Correlation Matrix")
            
            corr_matrix = filtered_data[sensor_columns].corr()
            
            fig = go.Figure(data=go.Heatmap(
                z=corr_matrix.values,
                x=[col.replace('sensor_', '').replace('_', ' ').title() for col in corr_matrix.columns],
                y=[col.replace('sensor_', '').replace('_', ' ').title() for col in corr_matrix.index],
                colorscale='RdBu',
                zmid=0,
                text=corr_matrix.values,
                texttemplate='%{text:.2f}',
                textfont={"size": 10},
                hoverongaps=False
            ))
            
            fig.update_layout(
                title="Feature Correlation Matrix",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        # Feature statistics during anomalies
        with col2:
            st.subheader("Feature Behavior During Anomalies")
            
            if 'true_anomaly' in filtered_data.columns and filtered_data['true_anomaly'].sum() > 0:
                normal_data = filtered_data[filtered_data['true_anomaly'] == 0][sensor_columns]
                anomaly_data = filtered_data[filtered_data['true_anomaly'] == 1][sensor_columns]
                
                # Calculate statistics
                stats_data = []
                for feature in sensor_columns:
                    normal_mean = normal_data[feature].mean()
                    anomaly_mean = anomaly_data[feature].mean()
                    difference = ((anomaly_mean - normal_mean) / normal_mean) * 100
                    
                    stats_data.append({
                        'Feature': feature.replace('sensor_', '').replace('_', ' ').title(),
                        'Normal Mean': normal_mean,
                        'Anomaly Mean': anomaly_mean,
                        'Difference (%)': difference
                    })
                
                stats_df = pd.DataFrame(stats_data)
                
                fig = px.bar(
                    stats_df,
                    x='Feature',
                    y='Difference (%)',
                    title="Mean Difference During Anomalies vs Normal",
                    color='Difference (%)',
                    color_continuous_scale='RdYlBu_r',
                    height=400
                )
                
                fig.update_layout(
                    xaxis_title="Feature",
                    yaxis_title="Percentage Difference",
                    xaxis_tickangle=-45
                )
                
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No anomalies available for feature analysis.")
    
    def create_export_section(self, filtered_data):
        """Create data export functionality."""
        st.header("📥 Data Export")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("📊 Export Filtered Data"):
                csv = filtered_data.to_csv()
                st.download_button(
                    label="Download Filtered Data CSV",
                    data=csv,
                    file_name=f"filtered_anomaly_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
        
        with col2:
            if st.button("📈 Export Anomalies Only"):
                if 'true_anomaly' in filtered_data.columns:
                    anomaly_data = filtered_data[filtered_data['true_anomaly'] == 1]
                    csv = anomaly_data.to_csv()
                    st.download_button(
                        label="Download Anomalies CSV",
                        data=csv,
                        file_name=f"anomalies_only_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
                else:
                    st.warning("No anomaly labels available.")
        
        with col3:
            if st.button("🎯 Export Model Results"):
                model_columns = [col for col in filtered_data.columns 
                               if col.endswith('_prediction') or col.endswith('_score')]
                if model_columns:
                    model_data = filtered_data[['true_anomaly'] + model_columns]
                    csv = model_data.to_csv()
                    st.download_button(
                        label="Download Model Results CSV",
                        data=csv,
                        file_name=f"model_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
                else:
                    st.warning("No model results available.")
    
    def run(self):
        """Run the main dashboard application."""
        # Title and description
        st.title("🔍 Multivariate Time Series Anomaly Detection Dashboard")
        st.markdown("""
        This interactive dashboard provides comprehensive analysis and visualization of 
        multivariate time series anomaly detection results. Explore your data, compare 
        models, and gain insights into detected anomalies.
        """)
        
        # Create sidebar controls
        settings = self.create_sidebar()
        
        if self.data is None:
            st.error("❌ No data available. Please run main.py first to generate anomaly detection results.")
            return
        
        # Filter data by date range
        filtered_data = self.filter_data_by_date(settings['date_range'])
        
        if len(filtered_data) == 0:
            st.warning("⚠️ No data available for the selected time range.")
            return
        
        # Create dashboard sections
        self.create_overview_metrics(filtered_data, settings['selected_model'])
        self.create_time_series_plot(filtered_data, settings)
        self.create_anomaly_score_analysis(filtered_data, settings)
        self.create_model_comparison(filtered_data)
        self.create_feature_analysis(filtered_data, settings)
        self.create_export_section(filtered_data)
        
        # Footer
        st.markdown("---")
        st.markdown("""
        **Anomaly Detection Dashboard** | Built with Streamlit and Plotly  
        *For questions or support, contact the Data Science Team*
        """)


def main():
    """Main function to run the Streamlit dashboard."""
    dashboard = AnomalyDetectionDashboard()
    dashboard.run()


if __name__ == "__main__":
    main()
