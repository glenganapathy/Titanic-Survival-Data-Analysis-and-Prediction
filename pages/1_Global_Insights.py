import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(layout="wide")

# --- DATA LOADING & FEATURE ENGINEERING ---
@st.cache_data
def load_data():
    url = 'https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv'
    df = pd.read_csv(url)
    
    # Basic preprocessing for visualizations
    df['Survived'] = df['Survived'].map({0: 'No', 1: 'Yes'})
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

    # Feature Engineering
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    rare_titles = {'Mlle', 'Ms', 'Mme', 'Lady', 'Countess', 'Dona', 'Sir', 'Jonkheer', 'Don', 'Major', 'Col', 'Capt'}
    df['Title'] = df['Title'].replace(list(rare_titles), 'Other')
    # Consolidate Dr, Rev to Other as they have similar survival rates
    df['Title'] = df['Title'].replace(['Dr', 'Rev'], 'Other')

    return df

df = load_data()

# --- PAGE CONTENT ---
st.title("🌎 Global Insights")
st.markdown("This page provides a high-level exploratory data analysis of the original Titanic dataset.")

# --- METRICS ---
total_passengers = len(df)
survival_rate = df['Survived'].value_counts(normalize=True)['Yes'] * 100
median_age = df['Age'].median()

col1, col2, col3 = st.columns(3)
col1.metric("Total Passengers", f"{total_passengers}")
col2.metric("Overall Survival Rate", f"{survival_rate:.1f}%")
col3.metric("Median Passenger Age", f"{median_age:.0f}")

st.divider()

# --- VISUALIZATIONS ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("Survival by Gender and Class")
    fig1 = px.bar(df.groupby(['Pclass', 'Sex', 'Survived'], as_index=False).size(), 
                  x="Pclass", y="size", color="Survived", barmode="group",
                  facet_col="Sex", title="Survival Counts by Ticket Class and Gender",
                  labels={"size": "Number of Passengers", "Pclass": "Ticket Class"},
                  color_discrete_map={"No": "#d62728", "Yes": "#2ca02c"})
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    st.subheader("Age Distribution by Survival")
    fig2 = px.histogram(df, x="Age", color="Survived", barmode="overlay",
                        title="Age Distribution of Survivors vs. Non-Survivors",
                        labels={"Age": "Passenger Age"},
                        color_discrete_map={"No": "#d62728", "Yes": "#2ca02c"})
    st.plotly_chart(fig2, use_container_width=True)

st.divider()

col3, col4 = st.columns(2)

with col3:
    st.subheader("Survival Rate by Title")
    survival_by_title = df.groupby('Title')['Survived'].value_counts(normalize=True).unstack().fillna(0)
    fig3 = px.bar(survival_by_title, y="Yes", title="Survival Rate by Passenger Title",
                  labels={"Yes": "Survival Rate"}, height=400)
    fig3.update_yaxes(range=[0, 1])
    st.plotly_chart(fig3, use_container_width=True)

with col4:
    st.subheader("Survival Rate by Family Size")
    survival_by_family = df.groupby('FamilySize')['Survived'].value_counts(normalize=True).unstack().fillna(0)
    fig4 = px.bar(survival_by_family, y="Yes", title="Survival Rate by Family Size",
                  labels={"Yes": "Survival Rate"}, height=400)
    fig4.update_yaxes(range=[0, 1])
    st.plotly_chart(fig4, use_container_width=True)

st.divider()

st.subheader("Fare vs. Age Analysis")
fig5 = px.scatter(df, x="Age", y="Fare", color="Survived",
                 title="Fare Paid vs. Age, Colored by Survival",
                 labels={"Age": "Passenger Age", "Fare": "Fare Paid"},
                 color_discrete_map={"No": "#d62728", "Yes": "#2ca02c"})
st.plotly_chart(fig5, use_container_width=True)

st.divider()

st.subheader("Embarkation Ports")
port_data = {
    'Port': ['Southampton', 'Cherbourg', 'Queenstown'],
    'lat': [50.9097, 49.6337, 51.8503],
    'lon': [-1.4044, -1.6178, -8.2943]
}
port_df = pd.DataFrame(port_data)
passenger_counts = df['Embarked'].value_counts().reset_index()
passenger_counts.columns = ['Embarked', 'Count']
port_mapping = {'S': 'Southampton', 'C': 'Cherbourg', 'Q': 'Queenstown'}
passenger_counts['Port'] = passenger_counts['Embarked'].map(port_mapping)
map_df = pd.merge(port_df, passenger_counts, on='Port')

fig6 = px.scatter_geo(map_df, lat='lat', lon='lon', size='Count', hover_name='Port', 
                      projection="natural earth", title="Passenger Counts by Port of Embarkation",
                      size_max=30)
st.plotly_chart(fig6, use_container_width=True)


st.subheader("Full Dataset")
st.dataframe(df)
