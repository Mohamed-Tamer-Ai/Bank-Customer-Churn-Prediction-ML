import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

# ML Libraries
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, confusion_matrix, classification_report, 
                            roc_auc_score, roc_curve)

# Page configuration
st.set_page_config(
    page_title="Bank Marketing Prediction",
    page_icon="🏦",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 42px;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 20px;
    }
    .sub-header {
        font-size: 24px;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 20px;
    }
    .metric-box {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Load and cache data
@st.cache_data
def load_data():
    df = pd.read_csv('bank.csv')
    return df

# Prepare data for model training
@st.cache_resource
def prepare_and_train_model(df):
    # Prepare the data
    df_model = df.copy()
    
    # Encode target
    df_model['deposit'] = df_model['deposit'].map({'yes': 1, 'no': 0})
    
    # Get categorical and numerical columns
    categorical_cols = df_model.select_dtypes(include='object').columns.tolist()
    numerical_cols = df_model.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    # Remove target from numerical if present
    if 'deposit' in numerical_cols:
        numerical_cols.remove('deposit')
    
    # One-hot encode categorical features
    df_encoded = pd.get_dummies(df_model, columns=categorical_cols, drop_first=True)
    
    # Prepare features and target
    X = df_encoded.drop('deposit', axis=1)
    y = df_encoded['deposit']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale numerical features
    scaler = StandardScaler()
    num_cols_in_X = [col for col in numerical_cols if col in X.columns]
    X_train[num_cols_in_X] = scaler.fit_transform(X_train[num_cols_in_X])
    X_test[num_cols_in_X] = scaler.transform(X_test[num_cols_in_X])
    
    # Train model
    model = HistGradientBoostingClassifier(random_state=42)
    model.fit(X_train, y_train)
    
    # Get predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_proba)
    }
    
    return model, scaler, X, y, X_test, y_test, y_pred, y_proba, metrics, num_cols_in_X

# Main app
def main():
    st.markdown('<p class="main-header">🏦 Bank Marketing Prediction App</p>', unsafe_allow_html=True)
    st.markdown("### Predict whether a customer will subscribe to a term deposit")
    
    # Load data
    try:
        df = load_data()
        model, scaler, X, y, X_test, y_test, y_pred, y_proba, metrics, num_cols = prepare_and_train_model(df)
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.info("Please make sure 'bank.csv' is in the same directory as app.py")
        return
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", 
                           ["🏠 Home", "📊 Data Exploration", "🤖 Make Prediction", 
                            "📈 Model Performance", "🔍 Feature Importance"])
    
    # HOME PAGE
    if page == "🏠 Home":
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Customers", len(df))
        with col2:
            st.metric("Subscribed (%)", f"{(df['deposit']=='yes').sum()/len(df)*100:.1f}%")
        with col3:
            st.metric("Model Accuracy", f"{metrics['accuracy']*100:.1f}%")
        
        st.markdown("---")
        st.markdown("### 📋 About This Project")
        st.write("""
        This application uses machine learning to predict whether a bank customer will subscribe to a term deposit 
        based on their demographic and campaign interaction data.
        
        **Dataset:** Bank Marketing Dataset from UCI Machine Learning Repository
        
        **Model:** Histogram Gradient Boosting Classifier
        
        **Features:**
        - 📊 Explore the dataset with interactive visualizations
        - 🤖 Make predictions for new customers
        - 📈 View model performance metrics
        - 🔍 Analyze feature importance
        """)
        
        st.markdown("### 🎯 Key Insights")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("##### Target Distribution")
            fig, ax = plt.subplots(figsize=(6, 4))
            deposit_counts = df['deposit'].value_counts()
            colors = ['#ff6b6b', '#4ecdc4']
            ax.pie(deposit_counts.values, labels=deposit_counts.index, autopct='%1.1f%%', 
                   startangle=90, colors=colors)
            ax.set_title('Deposit Subscription Distribution')
            st.pyplot(fig)
        
        with col2:
            st.markdown("##### Age Distribution")
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(df['age'], bins=30, color='#4ecdc4', edgecolor='black', alpha=0.7)
            ax.set_xlabel('Age')
            ax.set_ylabel('Frequency')
            ax.set_title('Customer Age Distribution')
            st.pyplot(fig)
    
    # DATA EXPLORATION PAGE
    elif page == "📊 Data Exploration":
        st.markdown("## 📊 Data Exploration")
        
        tab1, tab2, tab3 = st.tabs(["Dataset Overview", "Visualizations", "Statistical Summary"])
        
        with tab1:
            st.markdown("### Dataset Preview")
            st.dataframe(df.head(100), use_container_width=True)
            
            st.markdown("### Dataset Information")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Rows", df.shape[0])
            with col2:
                st.metric("Columns", df.shape[1])
            with col3:
                st.metric("Missing Values", df.isnull().sum().sum())
        
        with tab2:
            st.markdown("### 📈 Visualizations")
            
            # Job distribution
            st.markdown("#### Distribution by Job")
            fig, ax = plt.subplots(figsize=(12, 5))
            job_counts = df['job'].value_counts()
            sns.barplot(x=job_counts.values, y=job_counts.index, palette='viridis', ax=ax)
            ax.set_xlabel('Count')
            ax.set_ylabel('Job')
            ax.set_title('Distribution of Jobs')
            st.pyplot(fig)
            
            # Education vs Deposit
            st.markdown("#### Education Level vs Deposit Subscription")
            fig, ax = plt.subplots(figsize=(10, 5))
            education_deposit = pd.crosstab(df['education'], df['deposit'], normalize='index') * 100
            education_deposit.plot(kind='bar', ax=ax, color=['#ff6b6b', '#4ecdc4'])
            ax.set_xlabel('Education')
            ax.set_ylabel('Percentage')
            ax.set_title('Deposit Subscription Rate by Education Level')
            ax.legend(title='Deposit', labels=['No', 'Yes'])
            plt.xticks(rotation=45)
            st.pyplot(fig)
            
            # Marital status distribution
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Marital Status Distribution")
                fig, ax = plt.subplots(figsize=(6, 5))
                marital_counts = df['marital'].value_counts()
                ax.pie(marital_counts.values, labels=marital_counts.index, autopct='%1.1f%%', 
                       startangle=90, colors=['#ff6b6b', '#4ecdc4', '#ffd93d'])
                ax.set_title('Marital Status Distribution')
                st.pyplot(fig)
            
            with col2:
                st.markdown("#### Contact Type Distribution")
                fig, ax = plt.subplots(figsize=(6, 5))
                contact_counts = df['contact'].value_counts()
                ax.pie(contact_counts.values, labels=contact_counts.index, autopct='%1.1f%%', 
                       startangle=90, colors=['#6c5ce7', '#a29bfe', '#fd79a8'])
                ax.set_title('Contact Type Distribution')
                st.pyplot(fig)
            
            # Duration vs Deposit
            st.markdown("#### Call Duration vs Deposit Subscription")
            fig, ax = plt.subplots(figsize=(10, 5))
            df_deposit = df[df['deposit'] == 'yes']['duration']
            df_no_deposit = df[df['deposit'] == 'no']['duration']
            ax.hist([df_no_deposit, df_deposit], bins=50, label=['No Deposit', 'Deposit'], 
                   color=['#ff6b6b', '#4ecdc4'], alpha=0.7)
            ax.set_xlabel('Duration (seconds)')
            ax.set_ylabel('Frequency')
            ax.set_title('Call Duration Distribution by Deposit Outcome')
            ax.legend()
            st.pyplot(fig)
        
        with tab3:
            st.markdown("### 📊 Statistical Summary")
            st.dataframe(df.describe(), use_container_width=True)
            
            st.markdown("### Data Types")
            st.dataframe(pd.DataFrame({'Column': df.dtypes.index, 'Data Type': df.dtypes.values}),
                        use_container_width=True)
    
    # PREDICTION PAGE
    elif page == "🤖 Make Prediction":
        st.markdown("## 🤖 Make a Prediction")
        st.write("Enter customer information to predict subscription likelihood")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            age = st.number_input("Age", min_value=18, max_value=100, value=35)
            job = st.selectbox("Job", df['job'].unique())
            marital = st.selectbox("Marital Status", df['marital'].unique())
            education = st.selectbox("Education", df['education'].unique())
            default = st.selectbox("Has Credit Default?", df['default'].unique())
        
        with col2:
            balance = st.number_input("Account Balance", value=1000)
            housing = st.selectbox("Has Housing Loan?", df['housing'].unique())
            loan = st.selectbox("Has Personal Loan?", df['loan'].unique())
            contact = st.selectbox("Contact Type", df['contact'].unique())
            day = st.number_input("Day of Month", min_value=1, max_value=31, value=15)
        
        with col3:
            month = st.selectbox("Month", df['month'].unique())
            duration = st.number_input("Last Contact Duration (sec)", min_value=0, value=200)
            campaign = st.number_input("Number of Contacts", min_value=1, value=2)
            pdays = st.number_input("Days Since Last Contact", value=-1)
            previous = st.number_input("Previous Contacts", min_value=0, value=0)
            poutcome = st.selectbox("Previous Outcome", df['poutcome'].unique())
        
        if st.button("🔮 Predict", type="primary"):
            # Create input dataframe
            input_data = pd.DataFrame({
                'age': [age], 'job': [job], 'marital': [marital], 'education': [education],
                'default': [default], 'balance': [balance], 'housing': [housing], 'loan': [loan],
                'contact': [contact], 'day': [day], 'month': [month], 'duration': [duration],
                'campaign': [campaign], 'pdays': [pdays], 'previous': [previous], 
                'poutcome': [poutcome]
            })
            
            # Prepare input for prediction
            # Encode categorical variables
            input_encoded = pd.get_dummies(input_data)
            
            # Align with training data columns
            missing_cols = set(X.columns) - set(input_encoded.columns)
            for col in missing_cols:
                input_encoded[col] = 0
            input_encoded = input_encoded[X.columns]
            
            # Scale numerical features
            input_encoded[num_cols] = scaler.transform(input_encoded[num_cols])
            
            # Make prediction
            prediction = model.predict(input_encoded)[0]
            probability = model.predict_proba(input_encoded)[0]
            
            # Display results
            st.markdown("---")
            st.markdown("### 🎯 Prediction Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if prediction == 1:
                    st.success("### ✅ Will Subscribe")
                else:
                    st.error("### ❌ Will Not Subscribe")
            
            with col2:
                st.metric("Probability of Subscription", f"{probability[1]*100:.2f}%")
            
            with col3:
                st.metric("Confidence", f"{max(probability)*100:.2f}%")
            
            # Probability bar chart
            fig, ax = plt.subplots(figsize=(8, 4))
            classes = ['No', 'Yes']
            colors = ['#ff6b6b', '#4ecdc4']
            bars = ax.barh(classes, probability, color=colors)
            ax.set_xlabel('Probability')
            ax.set_title('Prediction Probabilities')
            ax.set_xlim([0, 1])
            
            for i, bar in enumerate(bars):
                width = bar.get_width()
                ax.text(width, bar.get_y() + bar.get_height()/2, 
                       f'{probability[i]*100:.1f}%', 
                       ha='left', va='center', fontweight='bold')
            
            st.pyplot(fig)
    
    # MODEL PERFORMANCE PAGE
    elif page == "📈 Model Performance":
        st.markdown("## 📈 Model Performance")
        
        # Metrics
        st.markdown("### Key Metrics")
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
        with col2:
            st.metric("Precision", f"{metrics['precision']*100:.2f}%")
        with col3:
            st.metric("Recall", f"{metrics['recall']*100:.2f}%")
        with col4:
            st.metric("F1-Score", f"{metrics['f1']*100:.2f}%")
        with col5:
            st.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Confusion Matrix
            st.markdown("### Confusion Matrix")
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                       xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
            ax.set_ylabel('Actual')
            ax.set_xlabel('Predicted')
            ax.set_title('Confusion Matrix')
            st.pyplot(fig)
        
        with col2:
            # ROC Curve
            st.markdown("### ROC Curve")
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.plot(fpr, tpr, color='#4ecdc4', lw=2, 
                   label=f'ROC Curve (AUC = {metrics["roc_auc"]:.3f})')
            ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title('ROC Curve')
            ax.legend(loc="lower right")
            ax.grid(alpha=0.3)
            st.pyplot(fig)
        
        # Classification Report
        st.markdown("### Classification Report")
        report_df = pd.DataFrame(classification_report(y_test, y_pred, 
                                                      target_names=['No', 'Yes'],
                                                      output_dict=True)).transpose()
        st.dataframe(report_df.style.highlight_max(axis=0, color='lightgreen'), 
                    use_container_width=True)
    
    # FEATURE IMPORTANCE PAGE
    elif page == "🔍 Feature Importance":
        st.markdown("## 🔍 Feature Importance")
        st.write("Understanding which features have the most impact on predictions")
        
        # Get feature importance
        if hasattr(model, 'feature_importances_'):
            feat_imp_df = pd.DataFrame({
                'Feature': X.columns,
                'Importance': model.feature_importances_
            }).sort_values(by='Importance', ascending=False)
            
            # Top 20 features
            top_20 = feat_imp_df.head(20)
            
            st.markdown("### Top 20 Most Important Features")
            
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.barplot(data=top_20, y='Feature', x='Importance', palette='viridis', ax=ax)
            ax.set_title('Top 20 Features by Importance')
            ax.set_xlabel('Importance Score')
            st.pyplot(fig)
            
            st.markdown("### Complete Feature Importance Table")
            st.dataframe(feat_imp_df, use_container_width=True, height=400)
            
            # Download button
            csv = feat_imp_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Feature Importance Data",
                data=csv,
                file_name="feature_importance.csv",
                mime="text/csv"
            )
        else:
            st.warning("Feature importance is not available for this model type.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        <p>🏦 Bank Marketing Prediction App | Built with Streamlit & Scikit-learn</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
