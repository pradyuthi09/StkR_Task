import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------------
# PAGE CONFIG
# -----------------------------------

st.set_page_config(
    page_title="Bike Demand Forecast",
    page_icon="🚴",
    layout="wide"
)

# -----------------------------------
# LOAD MODEL
# -----------------------------------

model = joblib.load("stacking_regressor.pkl")

# -----------------------------------
# HEADER
# -----------------------------------

st.markdown(
"""
<h1 style='text-align:center;color:#16a34a;'>
🚴 Smart Bike Rental Demand Forecasting
</h1>
""",
unsafe_allow_html=True
)

st.markdown(
"""
<h4 style='text-align:center;'>
Stacking Regression using Random Forest, Decision Tree,
KNN and Linear Regression
</h4>
""",
unsafe_allow_html=True
)

st.markdown("---")

# -----------------------------------
# KPI SECTION
# -----------------------------------

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Average Demand",
    "4504"
)

m2.metric(
    "Peak Demand",
    "8714"
)

m3.metric(
    "R² Score",
    "0.94"
)

m4.metric(
    "RMSE",
    "305"
)

st.markdown("---")

# -----------------------------------
# TABS
# -----------------------------------

tab1, tab2 = st.tabs(
    ["🚴 Demand Forecast", "📊 Analytics Dashboard"]
)

# ====================================================
# TAB 1
# ====================================================

with tab1:

    st.subheader("Enter Forecast Conditions")

    col1, col2 = st.columns(2)

    with col1:

        season = st.selectbox(
            "Season",
            [1, 2, 3, 4],
            help="1:Spring 2:Summer 3:Fall 4:Winter"
        )

        yr = st.selectbox(
            "Year",
            [0, 1],
            help="0:2011 1:2012"
        )

        mnth = st.slider(
            "Month",
            1,
            12,
            6
        )

        holiday = st.selectbox(
            "Holiday",
            [0, 1]
        )

        weekday = st.slider(
            "Weekday",
            0,
            6,
            3
        )

    with col2:

        workingday = st.selectbox(
            "Working Day",
            [0, 1]
        )

        weather = st.selectbox(
            "Weather Situation",
            [1, 2, 3]
        )

        temp = st.slider(
            "Temperature",
            0.0,
            1.0,
            0.5
        )

        atemp = st.slider(
            "Feels Like Temperature",
            0.0,
            1.0,
            0.5
        )

        hum = st.slider(
            "Humidity",
            0.0,
            1.0,
            0.5
        )

        windspeed = st.slider(
            "Wind Speed",
            0.0,
            1.0,
            0.3
        )

    st.markdown("")

    if st.button("🚴 Forecast Bike Demand"):

        data = np.array([[
            season,
            yr,
            mnth,
            holiday,
            weekday,
            workingday,
            weather,
            temp,
            atemp,
            hum,
            windspeed
        ]])

        prediction = model.predict(data)[0]

        st.markdown("---")

        c1, c2 = st.columns(2)

        with c1:

            st.metric(
                label="Expected Bike Rentals",
                value=f"{int(prediction)}"
            )

        with c2:

            if prediction < 2000:

                st.error(
                    "🔴 Low Demand Expected"
                )

            elif prediction < 5000:

                st.warning(
                    "🟡 Moderate Demand Expected"
                )

            else:

                st.success(
                    "🟢 High Demand Expected"
                )

# ====================================================
# TAB 2
# ====================================================

with tab2:

    st.subheader("Model Performance Comparison")

    comparison = pd.DataFrame({

        "Model": [
            "Decision Tree",
            "KNN",
            "Random Forest",
            "Stacking Regressor"
        ],

        "R² Score": [
            0.78,
            0.82,
            0.90,
            0.94
        ]
    })

    st.bar_chart(
        comparison.set_index("Model")
    )

    st.markdown("---")

    a1, a2 = st.columns(2)

    with a1:

        st.metric(
            "Best Model",
            "Stacking Regressor"
        )

    with a2:

        st.metric(
            "Highest R²",
            "0.94"
        )

    st.markdown("---")

    st.subheader("Performance Summary")

    st.dataframe(
        comparison,
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Model Information")

    info = pd.DataFrame({

        "Model": [
            "Decision Tree",
            "KNN",
            "Random Forest",
            "Linear Regression"
        ],

        "Role": [
            "Base Learner",
            "Base Learner",
            "Base Learner",
            "Meta Learner"
        ]
    })

    st.dataframe(
        info,
        use_container_width=True
    )