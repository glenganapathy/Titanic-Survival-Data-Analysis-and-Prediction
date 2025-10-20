import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

st.set_page_config(layout="wide")

# --- MODEL LOADING ---
@st.cache_resource
def load_model():
    return joblib.load('model/titanic_model.joblib')

model = load_model()

# --- UI HELPER FUNCTIONS ---
def create_gauge(probability):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        title={'text': "Survival Probability"},
        gauge={
            'axis': {'range': [None, 100]},
            'bar': {'color': "#DAA520"},  # Goldenrod for the indicator bar
            'steps': [
                {'range': [0, 30], 'color': '#d62728'},  # Red
                {'range': [30, 60], 'color': '#ff7f0e'},  # Orange
                {'range': [60, 100], 'color': '#2ca02c'}   # Green
            ],
        }))
    fig.update_layout(height=300)
    return fig

def get_explanations(pclass, sex, age):
    explanations = []
    if sex == 'Female':
        explanations.append("♀️ Being a woman was a significant advantage, as a higher proportion of females survived.")
    else:
        explanations.append("♂️ Being a man was a disadvantage, as fewer men survived.")

    if pclass == 1:
        explanations.append("🎟️ Your 1st Class ticket was a major factor in your favor. The wealthy had priority.")
    elif pclass == 3:
        explanations.append("🎟️ Your 3rd Class ticket was a significant disadvantage. Steerage passengers had the lowest survival rate.")

    if age < 16:
        explanations.append("👶 Your young age was a positive factor. 'Women and children first!' was often the reality.")
    elif age > 50:
        explanations.append("👴 Your age was a slight disadvantage, as older passengers were less likely to survive.")
    return explanations

def run_what_if_analysis(input_df, original_proba):
    best_scenario = None
    max_increase = 0

    # Scenario 1: Change of Sex
    df_sex_change = input_df.copy()
    original_sex = df_sex_change['Sex'].iloc[0]
    df_sex_change['Sex'] = 1 - original_sex # Flip 0 to 1 or 1 to 0
    new_proba_sex = model.predict_proba(df_sex_change)[0][1]
    increase = new_proba_sex - original_proba
    if increase > max_increase:
        max_increase = increase
        best_scenario = (f"If you had been {'Female' if original_sex == 0 else 'Male'}", new_proba_sex)

    # Scenario 2: Change of Class
    original_pclass = input_df['Pclass'].iloc[0]
    for pclass in [1, 2, 3]:
        if pclass != original_pclass:
            df_class_change = input_df.copy()
            df_class_change['Pclass'] = pclass
            new_proba_class = model.predict_proba(df_class_change)[0][1]
            increase = new_proba_class - original_proba
            if increase > max_increase:
                max_increase = increase
                best_scenario = (f"a {pclass}st Class ticket", new_proba_class)

    if best_scenario:
        return f"**Your best chance for survival?** {best_scenario[0]}. This change alone would have increased your survival odds to **{best_scenario[1]:.0%}**."
    return None

# --- PAGE CONFIG & STYLING ---
st.title("🚢 Survive the Titanic?")
st.markdown("Could you have survived the Titanic disaster? Enter your details below to find out your fate.")

ticket_style = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IM+Fell+English&display=swap');

.ticket-container {
    background-color: #f4f0e6; /* Parchment color */
    border: 2px solid #8c7853; /* Old paper border */
    border-radius: 15px;
    padding: 25px;
    font-family: 'IM Fell English', serif;
    display: flex;
    box-shadow: 5px 5px 15px rgba(0,0,0,0.2);
    color: #5a4a3b; /* Default dark text color for the ticket */
}
.ticket-main {
    flex-grow: 1;
    border-right: 2px dashed #8c7853;
    padding-right: 25px;
}
.ticket-stub {
    flex-basis: 150px;
    padding-left: 25px;
    text-align: center;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
}
.ticket-header h1 {
    font-size: 2.5rem;
    color: #5a4a3b;
    margin: 0;
    text-align: center;
}
.ticket-header p {
    font-size: 1rem;
    color: #5a4a3b;
    text-align: center;
    margin: 0;
}
.passenger-info {
    margin-top: 20px;
}
.passenger-info p { margin: 5px 0; }
.survived {
    color: #006400 !important; /* Dark Green */
    font-size: 3rem;
    font-weight: bold;
}
.perished {
    color: #8B0000 !important; /* Dark Red */
    font-size: 3rem;
    font-weight: bold;
}
</style>
"""
st.markdown(ticket_style, unsafe_allow_html=True)

# --- APP LAYOUT ---
left_column, right_column = st.columns(2)

with left_column:
    st.header("Enter Your Details")
    name = st.text_input("Passenger Name", "John Doe")
    pclass = st.selectbox("Ticket Class (Pclass)", [1, 2, 3])
    sex = st.radio("Sex", ['Male', 'Female'])
    age = st.slider("Age", 1, 80, 30)
    sibsp = st.number_input("Siblings/Spouses Aboard (SibSp)", 0, 10, 0)
    parch = st.number_input("Parents/Children Aboard (Parch)", 0, 10, 0)
    fare = st.number_input("Fare Paid", 0.0, value=30.0)
    embarked = st.selectbox("Port of Embarkation", ['Southampton', 'Cherbourg', 'Queenstown'])

with right_column:
    st.header("Your Boarding Pass")

    if st.button("See My Fate"):
        # --- PREDICTION LOGIC ---
        # Create a dictionary for the original inputs for display purposes
        original_inputs = {
            'Pclass': pclass, 'Sex': sex, 'Age': age,
            'SibSp': sibsp, 'Parch': parch, 'Fare': fare,
            'Embarked': embarked
        }
        
        # Create the DataFrame for the model
        input_df_processed = pd.DataFrame([original_inputs])

        # Preprocessing
        input_df_processed['Sex'] = input_df_processed['Sex'].map({'Male': 0, 'Female': 1})
        input_df_processed['Embarked_Q'] = 1 if embarked == 'Queenstown' else 0
        input_df_processed['Embarked_S'] = 1 if embarked == 'Southampton' else 0
        
        features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked_Q', 'Embarked_S']
        input_df_processed = input_df_processed[features]

        survival_proba = model.predict_proba(input_df_processed)[0][1]
        survived = survival_proba > 0.5

        # --- DISPLAY BOARDING PASS ---
        result_class = "survived" if survived else "perished"
        result_text = "SURVIVED" if survived else "PERISHED"
        class_suffixes = {1: 'st', 2: 'nd', 3: 'rd'}

        st.markdown(f"""
        <div class="ticket-container">
            <div class="ticket-main">
                <div class="ticket-header">
                    <h1>White Star Line</h1>
                    <p>R.M.S. Titanic</p>
                </div>
                <hr>
                <div class="passenger-info">
                    <p><strong>Passenger:</strong> {name.upper()}</p>
                    <p><strong>Class:</strong> {pclass}{class_suffixes[pclass]} Class</p>
                    <p><strong>Embarkation:</strong> {embarked}</p>
                </div>
            </div>
            <div class="ticket-stub">
                <p><strong>Age:</strong> {age}</p>
                <p><strong>Sex:</strong> {sex}</p>
                <hr>
                <p class="{result_class}">{result_text}</p>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)

        # --- WHAT-IF ANALYSIS ---
        what_if_result = run_what_if_analysis(input_df_processed, survival_proba)
        if what_if_result:
            st.info(what_if_result)

        # --- DISPLAY ML INSIGHTS REPORT ---
        with st.expander("Show ML Insights Report"):
            st.subheader("Survival Probability Gauge")
            st.plotly_chart(create_gauge(survival_proba), use_container_width=True)

            st.subheader("Factors in Your Fate")
            explanations = get_explanations(pclass, sex, age)
            for explanation in explanations:
                st.info(explanation)

            st.subheader("What Mattered Most (Model's View)")
            feature_importances = pd.DataFrame(model.feature_importances_, index=features, columns=['Importance']).sort_values('Importance', ascending=True)
            st.bar_chart(feature_importances)
