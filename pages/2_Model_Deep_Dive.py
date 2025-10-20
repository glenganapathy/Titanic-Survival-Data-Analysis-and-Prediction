import streamlit as st
import pandas as pd
import joblib
import plotly.figure_factory as ff
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, roc_auc_score

st.set_page_config(layout="wide")

# --- DATA & MODEL LOADING ---
@st.cache_data
def load_source_data():
    url = 'https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv'
    return pd.read_csv(url)

@st.cache_resource
def load_model():
    return joblib.load('model/titanic_model.joblib')

df_source = load_source_data()
model = load_model()

# --- REPRODUCE TEST SET FOR EVALUATION ---
# This section mimics the preprocessing in the model_creation.ipynb notebook
def preprocess_for_evaluation(df):
    df_processed = df.copy()
    df_processed['Age'] = df_processed['Age'].fillna(df_processed['Age'].median())
    df_processed['Sex'] = df_processed['Sex'].map({'male': 0, 'female': 1})
    df_processed = pd.get_dummies(df_processed, columns=['Embarked'], drop_first=True)
    
    for col in ['Embarked_Q', 'Embarked_S']:
        if col in df_processed.columns:
            df_processed[col] = df_processed[col].astype(int)

    features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked_Q', 'Embarked_S']
    
    for feature in features:
        if feature not in df_processed.columns:
            df_processed[feature] = 0
            
    X = df_processed[features]
    y = df_processed['Survived']
    return train_test_split(X, y, test_size=0.2, random_state=42)

X_train, X_test, y_train, y_test = preprocess_for_evaluation(df_source)
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]


# --- PAGE CONTENT ---
st.title("⚙️ Model Deep Dive")
st.markdown("This page breaks down the machine learning model, its features, and its performance.")

# --- FEATURE EXPLANATION ---
st.header("Model Features")
st.markdown("""
The model uses the following 8 features to predict survival. These were selected from the original dataset based on their predictive power and to avoid issues like data leakage.
- **Pclass:** The passenger's ticket class (1, 2, or 3).
- **Sex:** The passenger's gender (Male or Female).
- **Age:** The passenger's age.
- **SibSp:** The number of siblings or spouses the passenger had aboard.
- **Parch:** The number of parents or children the passenger had aboard.
- **Fare:** The amount of money the passenger paid for their ticket.
- **Embarked_Q & Embarked_S:** Columns representing the port of embarkation (Queenstown or Southampton). This is a result of one-hot encoding the original 'Embarked' column.
""")

st.divider()

# --- MODEL PERFORMANCE ---
st.header("Model Performance Evaluation")
st.markdown("The model was evaluated on a held-out test set (20% of the original data) that it never saw during training.")

col1, col2 = st.columns((1, 2))

with col1:
    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    z = cm[::-1]
    x = ['Predicted Negative', 'Predicted Positive']
    y =  ['Actual Positive', 'Actual Negative'][::-1]
    
    fig_cm = ff.create_annotated_heatmap(z, x=x, y=y, annotation_text=z, colorscale='Blues')
    fig_cm.update_layout(title_text='<b>Confusion Matrix</b>', xaxis_title="Predicted", yaxis_title="Actual")
    st.plotly_chart(fig_cm, use_container_width=True)

with col2:
    st.subheader("Classification Report")
    report = classification_report(y_test, y_pred, target_names=['Did not Survive', 'Survived'])
    st.code(report, language='text')
    st.markdown("**Key Metrics Explained:**")
    st.markdown("""- **Precision:** Of all the passengers the model predicted would survive, how many actually did? 
- **Recall:** Of all the passengers who actually survived, how many did the model correctly identify?
- **F1-Score:** A weighted average of Precision and Recall. A score of 1.0 is a perfect model.""")

st.divider()

# --- ROC CURVE ---
st.header("ROC Curve & AUC Score")
st.markdown("""
The **Receiver Operating Characteristic (ROC) Curve** is a fundamental tool for evaluating binary classifiers. 
- It plots the **True Positive Rate** (Recall) against the **False Positive Rate** at various threshold settings.
- The diagonal dotted line represents a random guess (like flipping a coin). A good model stays as far away from this line as possible (towards the top-left corner).
- The **Area Under the Curve (AUC)** summarizes the curve into a single number. An AUC of 1.0 represents a perfect model, while an AUC of 0.5 represents a model no better than random chance.
""")

fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
auc_score = roc_auc_score(y_test, y_pred_proba)

fig_roc = px.area(x=fpr, y=tpr, title=f'ROC Curve (AUC = {auc_score:.4f})',
                  labels=dict(x='False Positive Rate', y='True Positive Rate'),
                  width=700, height=500)
fig_roc.add_shape(type='line', line=dict(dash='dash'), x0=0, x1=1, y0=0, y1=1)

st.plotly_chart(fig_roc, use_container_width=True)

st.divider()

# --- FEATURE IMPORTANCE ---
st.header("What Mattered Most to the Model?")
st.markdown("The chart below shows the global feature importances. It indicates which factors the model weighed most heavily on average across all predictions.")
features_list = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked_Q', 'Embarked_S']
feature_importances = pd.DataFrame(model.feature_importances_, index=features_list, columns=['Importance']).sort_values('Importance', ascending=False)
st.bar_chart(feature_importances)
