# 🏦 Bank Marketing Prediction App

A machine learning web application built with Streamlit that predicts whether a bank customer will subscribe to a term deposit based on their demographic and campaign interaction data.

## 📋 Features

- **Data Exploration**: Interactive visualizations of the bank marketing dataset
- **Prediction Interface**: User-friendly form to predict customer subscription likelihood
- **Model Performance**: Detailed metrics, confusion matrix, and ROC curve
- **Feature Importance**: Analysis of which features impact predictions the most

## 🚀 How to Run Locally

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation Steps

1. **Clone or download this project folder**

2. **Make sure your folder structure looks like this:**
   ```
   your-project-folder/
   ├── app.py
   ├── bank.csv
   ├── requirements.txt
   └── README.md
   ```

3. **Install required packages:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

5. **Open your browser:**
   - The app will automatically open at `http://localhost:8501`
   - If it doesn't open automatically, navigate to the URL shown in your terminal

## 🌐 Deploy to Streamlit Cloud

### Step-by-Step Deployment:

1. **Create a GitHub Repository:**
   - Go to [GitHub](https://github.com) and create a new repository
   - Upload these files: `app.py`, `bank.csv`, `requirements.txt`, `README.md`

2. **Deploy on Streamlit Cloud:**
   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Sign in with your GitHub account
   - Click "New app"
   - Select your repository, branch (usually `main`), and `app.py`
   - Click "Deploy"

3. **Wait for deployment:**
   - Streamlit will install dependencies and launch your app
   - You'll get a public URL to share with others!

## 📊 Dataset

This app uses the Bank Marketing Dataset which contains information about:
- Customer demographics (age, job, marital status, education)
- Financial information (balance, loans)
- Campaign details (contact type, duration, number of contacts)
- Target variable: Whether the customer subscribed to a term deposit

## 🤖 Model

- **Algorithm**: Histogram Gradient Boosting Classifier
- **Accuracy**: ~85%
- **Features**: 16 input features with one-hot encoding for categorical variables

## 📱 App Pages

1. **Home**: Overview and key insights
2. **Data Exploration**: Dataset preview and visualizations
3. **Make Prediction**: Interactive form to predict new customers
4. **Model Performance**: Metrics, confusion matrix, ROC curve
5. **Feature Importance**: Top features influencing predictions

## 🛠️ Technologies Used

- **Streamlit**: Web framework
- **Scikit-learn**: Machine learning
- **Pandas**: Data manipulation
- **Matplotlib & Seaborn**: Visualizations
- **NumPy**: Numerical operations

## 📝 Notes

- The model is trained automatically when the app starts
- All data preprocessing is handled internally
- The app caches data and model to improve performance

## 🤝 Support

If you encounter any issues:
1. Make sure all files are in the same directory
2. Check that `bank.csv` is present and properly formatted
3. Verify all dependencies are installed correctly
4. Try clearing Streamlit cache: `streamlit cache clear`

## 📄 License

This project is for educational purposes.

---

**Happy Predicting! 🎯**
