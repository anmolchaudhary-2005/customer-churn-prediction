# ============================================================
# CHURNIQ - CUSTOMER CHURN PREDICTION & RETENTION ANALYTICS
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ChurnIQ",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    /* =====================================================
       GLOBAL
       ===================================================== */

    .stApp {
        background:
            radial-gradient(
                circle at 10% 10%,
                rgba(0, 229, 255, 0.07),
                transparent 25%
            ),
            radial-gradient(
                circle at 90% 90%,
                rgba(23, 184, 144, 0.06),
                transparent 25%
            ),
            #0B132B;
    }

    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }

    /* =====================================================
       SIDEBAR
       ===================================================== */

    section[data-testid="stSidebar"] {
        background: #0B132B;
        border-right: 1px solid #2A3A60;
    }

    section[data-testid="stSidebar"] > div {
        background: #0B132B;
    }

    section[data-testid="stSidebar"] * {
        color: #FFFFFF;
    }

    /* =====================================================
       HEADINGS
       ===================================================== */

    h1, h2, h3, h4 {
        color: #FFFFFF !important;
    }

    p {
        color: #CBD5E1;
    }

    /* =====================================================
       SELECTBOX
       ===================================================== */

    div[data-baseweb="select"] > div {
        background-color: #1C2541 !important;
        border: 1px solid #2A3A60 !important;
        color: #FFFFFF !important;
        border-radius: 10px !important;
    }

    div[data-baseweb="select"] span {
        color: #FFFFFF !important;
    }

    /* =====================================================
       NUMBER INPUT
       ===================================================== */

    div[data-testid="stNumberInput"] input {
        background-color: #1C2541 !important;
        color: #FFFFFF !important;
        border: 1px solid #2A3A60 !important;
    }

    div[data-testid="stTextInput"] input {
        background-color: #1C2541 !important;
        color: #FFFFFF !important;
        border: 1px solid #2A3A60 !important;
    }

    /* =====================================================
       BUTTONS
       ===================================================== */

    .stButton > button {
        width: 100%;
        min-height: 48px;
        border-radius: 12px;
        border: 1px solid #00E5FF;
        background: #00E5FF;
        color: #0B132B;
        font-weight: 800;
        font-size: 15px;
    }

    .stButton > button:hover {
        background: #17B890;
        border-color: #17B890;
        color: #FFFFFF;
    }

    /* =====================================================
       RADIO
       ===================================================== */

    div[data-testid="stRadio"] label {
        color: #CBD5E1 !important;
    }

    /* =====================================================
       METRICS
       ===================================================== */

    div[data-testid="stMetric"] {
        background: #1C2541;
        border: 1px solid #2A3A60;
        border-radius: 15px;
        padding: 18px;
    }

    div[data-testid="stMetricLabel"] {
        color: #8D99AE !important;
    }

    div[data-testid="stMetricValue"] {
        color: #FFFFFF !important;
    }

    /* =====================================================
       DATAFRAME
       ===================================================== */

    div[data-testid="stDataFrame"] {
        border: 1px solid #2A3A60;
        border-radius: 12px;
    }

    /* =====================================================
       TABS
       ===================================================== */

    button[data-baseweb="tab"] {
        color: #8D99AE !important;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: #00E5FF !important;
    }

    /* =====================================================
       ALERTS
       ===================================================== */

    div[data-testid="stAlert"] {
        border-radius: 12px;
    }

    /* =====================================================
       HIDE STREAMLIT DEFAULT ELEMENTS
       ===================================================== */

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    header {
        background: transparent !important;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_dataset():

    possible_files = [
        "WA_Fn-UseC_-Telco-Customer-Churn.csv",
        "data/WA_Fn-UseC_-Telco-Customer-Churn.csv",
        "telco_customer_churn.csv",
        "data/telco_customer_churn.csv"
    ]

    for file_path in possible_files:

        try:
            loaded_data = pd.read_csv(file_path)
            return loaded_data

        except FileNotFoundError:
            continue

    return None


df = load_dataset()


# ============================================================
# DATASET CHECK
# ============================================================

if df is None:

    st.error("Dataset not found.")

    st.write(
        "Please place your CSV file in the same folder as "
        "`app.py`."
    )

    st.code(
        "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    )

    st.stop()


# ============================================================
# DATA PREPARATION
# ============================================================

data = df.copy()


# Convert TotalCharges to numeric

if "TotalCharges" in data.columns:

    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"],
        errors="coerce"
    )


# Check target

if "Churn" not in data.columns:

    st.error(
        "The dataset must contain a 'Churn' column."
    )

    st.stop()


# Remove rows where target is missing

data = data.dropna(
    subset=["Churn"]
).copy()


# ============================================================
# MODEL DATA
# ============================================================

if "customerID" in data.columns:

    model_data = data.drop(
        columns=["customerID"]
    ).copy()

else:

    model_data = data.copy()


X = model_data.drop(
    columns=["Churn"]
)

y = model_data["Churn"]


# ============================================================
# MODEL BUILDING
# ============================================================

@st.cache_resource
def train_model(X, y):

    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()


    # --------------------------------------------------------
    # NUMERICAL PIPELINE
    # --------------------------------------------------------

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )


    # --------------------------------------------------------
    # CATEGORICAL PIPELINE
    # --------------------------------------------------------

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore"
                )
            )
        ]
    )


    # --------------------------------------------------------
    # PREPROCESSOR
    # --------------------------------------------------------

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_columns
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        ]
    )


    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    classifier = LogisticRegression(
        max_iter=2000,
        random_state=42
    )


    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "classifier",
                classifier
            )
        ]
    )


    # --------------------------------------------------------
    # TRAIN TEST SPLIT
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )


    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    pipeline.fit(
        X_train,
        y_train
    )


    # --------------------------------------------------------
    # PREDICTIONS
    # --------------------------------------------------------

    predictions = pipeline.predict(
        X_test
    )

    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]


    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        pos_label="Yes",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        pos_label="Yes",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        pos_label="Yes",
        zero_division=0
    )

    auc = roc_auc_score(
        y_test,
        probabilities
    )


    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc
    }


    return (
        pipeline,
        X_train,
        X_test,
        y_train,
        y_test,
        predictions,
        probabilities,
        metrics,
        numerical_columns,
        categorical_columns
    )


(
    model,
    X_train,
    X_test,
    y_train,
    y_test,
    test_predictions,
    test_probabilities,
    metrics,
    numerical_columns,
    categorical_columns
) = train_model(X, y)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        # ⚡ ChurnIQ

        **Customer Intelligence Platform**

        ---
        """,
        unsafe_allow_html=True
    )


    # IMPORTANT:
    # Churn Prediction is FIRST and index=0
    page = st.radio(
        "Navigation",
        [
            "Churn Prediction",
            "Dashboard",
            "Model Analytics",
            "Customer Data"
        ],
        index=0,
        key="navigation"
    )


    st.markdown("---")


    st.markdown(
        "### Active Model"
    )

    st.info(
        "Logistic Regression"
    )

    st.metric(
        "ROC-AUC",
        f"{metrics['auc']:.3f}"
    )


    st.markdown("---")

    st.caption(
        "ChurnIQ v1.0"
    )

    st.caption(
        "Machine Learning • Analytics • Retention"
    )


# ============================================================
# MAIN HEADER
# ============================================================

st.markdown(
    "# ⚡ ChurnIQ"
)

st.markdown(
    "### Customer Churn Prediction & Retention Analytics"
)

st.markdown(
    "Predict customer churn risk, understand customer behavior, "
    "and identify customers who may need retention attention."
)

st.markdown("---")


# ============================================================
# CHURN PREDICTION PAGE
# ============================================================

if page == "Churn Prediction":

    st.header("🎯 Customer Churn Prediction")

    st.caption(
        "Enter customer information to estimate their probability of churn."
    )


    # ========================================================
    # PROFILE
    # ========================================================

    st.subheader("👤 Customer Profile")

    col1, col2, col3 = st.columns(3)


    with col1:

        gender = st.selectbox(
            "Gender",
            [
                "Female",
                "Male"
            ],
            key="gender"
        )

        senior = st.selectbox(
            "Senior Citizen",
            [
                "No",
                "Yes"
            ],
            key="senior"
        )

        partner = st.selectbox(
            "Partner",
            [
                "No",
                "Yes"
            ],
            key="partner"
        )

        dependents = st.selectbox(
            "Dependents",
            [
                "No",
                "Yes"
            ],
            key="dependents"
        )


    with col2:

        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=100,
            value=12,
            step=1,
            key="tenure"
        )

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            max_value=1000.0,
            value=70.0,
            step=1.0,
            key="monthly_charges"
        )

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            max_value=100000.0,
            value=840.0,
            step=10.0,
            key="total_charges"
        )


    with col3:

        contract = st.selectbox(
            "Contract",
            [
                "Month-to-month",
                "One year",
                "Two year"
            ],
            key="contract"
        )

        phone_service = st.selectbox(
            "Phone Service",
            [
                "No",
                "Yes"
            ],
            key="phone_service"
        )

        paperless = st.selectbox(
            "Paperless Billing",
            [
                "No",
                "Yes"
            ],
            key="paperless"
        )

        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ],
            key="payment"
        )


    # ========================================================
    # SERVICES
    # ========================================================

    st.markdown("---")

    st.subheader("📡 Services")


    col1, col2, col3 = st.columns(3)


    with col1:

        multiple_lines = st.selectbox(
            "Multiple Lines",
            [
                "No",
                "Yes",
                "No phone service"
            ],
            key="multiple_lines"
        )

        internet_service = st.selectbox(
            "Internet Service",
            [
                "DSL",
                "Fiber optic",
                "No"
            ],
            key="internet_service"
        )


    with col2:

        online_security = st.selectbox(
            "Online Security",
            [
                "No",
                "Yes",
                "No internet service"
            ],
            key="online_security"
        )

        online_backup = st.selectbox(
            "Online Backup",
            [
                "No",
                "Yes",
                "No internet service"
            ],
            key="online_backup"
        )

        device_protection = st.selectbox(
            "Device Protection",
            [
                "No",
                "Yes",
                "No internet service"
            ],
            key="device_protection"
        )


    with col3:

        tech_support = st.selectbox(
            "Tech Support",
            [
                "No",
                "Yes",
                "No internet service"
            ],
            key="tech_support"
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            [
                "No",
                "Yes",
                "No internet service"
            ],
            key="streaming_tv"
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            [
                "No",
                "Yes",
                "No internet service"
            ],
            key="streaming_movies"
        )


    # ========================================================
    # PREDICT BUTTON
    # ========================================================

    st.markdown("---")

    predict_button = st.button(
        "🔮 Predict Customer Churn",
        type="primary",
        key="predict_button"
    )


    # ========================================================
    # PREDICTION
    # ========================================================

    if predict_button:

        customer = pd.DataFrame(
            {
                "SeniorCitizen": [
                    1 if senior == "Yes" else 0
                ],

                "tenure": [
                    tenure
                ],

                "MonthlyCharges": [
                    monthly_charges
                ],

                "TotalCharges": [
                    total_charges
                ],

                "gender": [
                    gender
                ],

                "Partner": [
                    partner
                ],

                "Dependents": [
                    dependents
                ],

                "PhoneService": [
                    phone_service
                ],

                "MultipleLines": [
                    multiple_lines
                ],

                "InternetService": [
                    internet_service
                ],

                "OnlineSecurity": [
                    online_security
                ],

                "OnlineBackup": [
                    online_backup
                ],

                "DeviceProtection": [
                    device_protection
                ],

                "TechSupport": [
                    tech_support
                ],

                "StreamingTV": [
                    streaming_tv
                ],

                "StreamingMovies": [
                    streaming_movies
                ],

                "Contract": [
                    contract
                ],

                "PaperlessBilling": [
                    paperless
                ],

                "PaymentMethod": [
                    payment
                ]
            }
        )


        # ----------------------------------------------------
        # PREDICT
        # ----------------------------------------------------

        probability = model.predict_proba(
            customer
        )[0][1]


        prediction = (
            "Yes"
            if probability >= 0.50
            else "No"
        )


        probability_percent = probability * 100


        # ----------------------------------------------------
        # RISK
        # ----------------------------------------------------

        if probability >= 0.70:

            risk = "HIGH RISK"

        elif probability >= 0.40:

            risk = "MEDIUM RISK"

        else:

            risk = "LOW RISK"


        # ----------------------------------------------------
        # RESULT
        # ----------------------------------------------------

        st.markdown("---")

        st.subheader("📊 Prediction Result")


        result_col1, result_col2, result_col3 = st.columns(3)


        with result_col1:

            st.metric(
                "Churn Probability",
                f"{probability_percent:.2f}%"
            )


        with result_col2:

            if prediction == "Yes":

                st.error(
                    "⚠️ CUSTOMER LIKELY TO CHURN"
                )

            else:

                st.success(
                    "✓ CUSTOMER LIKELY TO STAY"
                )


        with result_col3:

            if risk == "HIGH RISK":

                st.error(risk)

            elif risk == "MEDIUM RISK":

                st.warning(risk)

            else:

                st.success(risk)


        # ----------------------------------------------------
        # PROBABILITY BAR
        # ----------------------------------------------------

        st.write("")

        st.progress(
            float(probability),
            text=f"Churn Risk: {probability_percent:.1f}%"
        )


        # ----------------------------------------------------
        # RECOMMENDATIONS
        # ----------------------------------------------------

        st.subheader(
            "💡 Recommended Retention Actions"
        )


        recommendations = []


        if contract == "Month-to-month":

            recommendations.append(
                "Offer an incentive to move the customer "
                "to a longer-term contract."
            )


        if tenure < 12:

            recommendations.append(
                "The customer has relatively short tenure. "
                "Consider an early-stage retention campaign."
            )


        if monthly_charges > 80:

            recommendations.append(
                "Monthly charges are relatively high. "
                "Consider personalized pricing or bundled services."
            )


        if internet_service == "Fiber optic":

            recommendations.append(
                "Review Fiber optic service quality and "
                "customer support satisfaction."
            )


        if online_security == "No":

            recommendations.append(
                "Consider offering Online Security "
                "to increase customer value."
            )


        if tech_support == "No":

            recommendations.append(
                "Consider offering technical support "
                "to improve customer experience."
            )


        if payment == "Electronic check":

            recommendations.append(
                "Consider encouraging automatic payment "
                "methods for greater convenience."
            )


        if not recommendations:

            recommendations.append(
                "Maintain regular engagement and continue "
                "monitoring this customer's churn risk."
            )


        for recommendation in recommendations:

            st.info(
                "• " + recommendation
            )


# ============================================================
# DASHBOARD
# ============================================================

elif page == "Dashboard":

    st.header("📊 Executive Dashboard")

    st.caption(
        "High-level overview of customer churn and retention."
    )


    # ========================================================
    # KPIs
    # ========================================================

    total_customers = len(data)


    churned = (
        data["Churn"]
        .astype(str)
        .str.strip()
        .eq("Yes")
        .sum()
    )


    churn_rate = (
        churned / total_customers
        if total_customers > 0
        else 0
    )


    avg_tenure = pd.to_numeric(
        data["tenure"],
        errors="coerce"
    ).mean()


    avg_monthly = pd.to_numeric(
        data["MonthlyCharges"],
        errors="coerce"
    ).mean()


    col1, col2, col3, col4 = st.columns(4)


    with col1:

        st.metric(
            "Total Customers",
            f"{total_customers:,}"
        )


    with col2:

        st.metric(
            "Churned Customers",
            f"{churned:,}"
        )


    with col3:

        st.metric(
            "Churn Rate",
            f"{churn_rate:.1%}"
        )


    with col4:

        st.metric(
            "Average Tenure",
            f"{avg_tenure:.1f} months"
        )


    st.markdown("---")


    # ========================================================
    # CHARTS
    # ========================================================

    chart_col1, chart_col2 = st.columns(2)


    with chart_col1:

        st.subheader(
            "Churn Distribution"
        )


        churn_distribution = (
            data["Churn"]
            .value_counts()
        )


        fig, ax = plt.subplots(
            figsize=(7, 4)
        )


        ax.bar(
            churn_distribution.index,
            churn_distribution.values
        )


        ax.set_xlabel(
            "Churn Status"
        )

        ax.set_ylabel(
            "Number of Customers"
        )

        ax.set_title(
            "Customers by Churn Status"
        )


        fig.tight_layout()

        st.pyplot(
            fig,
            use_container_width=True
        )

        plt.close(fig)


    with chart_col2:

        st.subheader(
            "Churn by Contract"
        )


        contract_data = pd.crosstab(
            data["Contract"],
            data["Churn"],
            normalize="index"
        ) * 100


        if "Yes" in contract_data.columns:

            fig, ax = plt.subplots(
                figsize=(7, 4)
            )


            ax.bar(
                contract_data.index,
                contract_data["Yes"]
            )


            ax.set_ylabel(
                "Churn Rate (%)"
            )

            ax.set_xlabel(
                "Contract"
            )

            ax.set_title(
                "Churn Rate by Contract"
            )


            plt.xticks(
                rotation=20
            )


            fig.tight_layout()

            st.pyplot(
                fig,
                use_container_width=True
            )

            plt.close(fig)


    # ========================================================
    # BUSINESS INSIGHTS
    # ========================================================

    st.markdown("---")

    st.subheader(
        "💡 Business Insights"
    )


    insight_col1, insight_col2, insight_col3 = st.columns(3)


    with insight_col1:

        st.info(
            "🎯 **Risk Identification**\n\n"
            "Use individual customer predictions "
            "to identify customers requiring retention attention."
        )


    with insight_col2:

        st.info(
            "📈 **Behavior Analysis**\n\n"
            "Analyze the relationship between customer "
            "services, contracts and churn."
        )


    with insight_col3:

        st.info(
            "🚀 **Retention Strategy**\n\n"
            "Convert machine learning predictions "
            "into targeted retention campaigns."
        )


# ============================================================
# MODEL ANALYTICS
# ============================================================

elif page == "Model Analytics":

    st.header("🤖 Model Analytics")

    st.caption(
        "Performance evaluation of the Logistic Regression model."
    )


    # ========================================================
    # METRICS
    # ========================================================

    col1, col2, col3, col4, col5 = st.columns(5)


    with col1:

        st.metric(
            "Accuracy",
            f"{metrics['accuracy']:.3f}"
        )


    with col2:

        st.metric(
            "Precision",
            f"{metrics['precision']:.3f}"
        )


    with col3:

        st.metric(
            "Recall",
            f"{metrics['recall']:.3f}"
        )


    with col4:

        st.metric(
            "F1 Score",
            f"{metrics['f1']:.3f}"
        )


    with col5:

        st.metric(
            "ROC-AUC",
            f"{metrics['auc']:.3f}"
        )


    st.markdown("---")


    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    chart_col1, chart_col2 = st.columns(2)


    with chart_col1:

        st.subheader(
            "Confusion Matrix"
        )


        cm = confusion_matrix(
            y_test,
            test_predictions,
            labels=[
                "No",
                "Yes"
            ]
        )


        fig, ax = plt.subplots(
            figsize=(6, 5)
        )


        ax.imshow(cm)


        ax.set_xticks(
            [0, 1]
        )

        ax.set_yticks(
            [0, 1]
        )


        ax.set_xticklabels(
            [
                "Predicted No",
                "Predicted Yes"
            ]
        )


        ax.set_yticklabels(
            [
                "Actual No",
                "Actual Yes"
            ]
        )


        ax.set_xlabel(
            "Prediction"
        )

        ax.set_ylabel(
            "Actual"
        )


        for i in range(2):

            for j in range(2):

                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    fontsize=16
                )


        ax.set_title(
            "Confusion Matrix"
        )


        fig.tight_layout()

        st.pyplot(
            fig,
            use_container_width=True
        )

        plt.close(fig)


    # ========================================================
    # ROC CURVE
    # ========================================================

    with chart_col2:

        st.subheader(
            "ROC Curve"
        )


        y_binary = (
            y_test == "Yes"
        ).astype(int)


        fpr, tpr, thresholds = roc_curve(
            y_binary,
            test_probabilities
        )


        fig, ax = plt.subplots(
            figsize=(6, 5)
        )


        ax.plot(
            fpr,
            tpr,
            label=f"AUC = {metrics['auc']:.3f}"
        )


        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--"
        )


        ax.set_xlabel(
            "False Positive Rate"
        )

        ax.set_ylabel(
            "True Positive Rate"
        )


        ax.set_title(
            "ROC Curve"
        )


        ax.legend()


        fig.tight_layout()

        st.pyplot(
            fig,
            use_container_width=True
        )

        plt.close(fig)


    # ========================================================
    # FEATURE IMPORTANCE
    # ========================================================

    st.markdown("---")

    st.subheader(
        "📌 Top Churn Drivers"
    )


    try:

        preprocessor = model.named_steps[
            "preprocessor"
        ]


        classifier = model.named_steps[
            "classifier"
        ]


        feature_names = (
            preprocessor
            .get_feature_names_out()
        )


        coefficients = (
            classifier.coef_[0]
        )


        importance_df = pd.DataFrame(
            {
                "Feature": feature_names,
                "Coefficient": coefficients,
                "Absolute Importance": np.abs(
                    coefficients
                )
            }
        )


        importance_df = (
            importance_df
            .sort_values(
                "Absolute Importance",
                ascending=False
            )
            .head(15)
        )


        importance_df = (
            importance_df
            .sort_values(
                "Absolute Importance"
            )
        )


        fig, ax = plt.subplots(
            figsize=(10, 7)
        )


        ax.barh(
            importance_df["Feature"],
            importance_df["Coefficient"]
        )


        ax.set_xlabel(
            "Coefficient"
        )


        ax.set_ylabel(
            "Feature"
        )


        ax.set_title(
            "Top Features Influencing Churn"
        )


        fig.tight_layout()

        st.pyplot(
            fig,
            use_container_width=True
        )

        plt.close(fig)


    except Exception as error:

        st.warning(
            "Feature importance could not be displayed."
        )


    # ========================================================
    # METRIC EXPLANATION
    # ========================================================

    st.markdown("---")

    st.subheader(
        "📚 Model Metrics Explained"
    )


    explanation_col1, explanation_col2 = st.columns(2)


    with explanation_col1:

        st.info(
            "**Accuracy**\n\n"
            "Percentage of total predictions that were correct."
        )


        st.info(
            "**Precision**\n\n"
            "Among customers predicted to churn, "
            "how many actually churned."
        )


        st.info(
            "**Recall**\n\n"
            "Among actual churners, how many were "
            "correctly identified."
        )


    with explanation_col2:

        st.info(
            "**F1 Score**\n\n"
            "Balances precision and recall into one metric."
        )


        st.info(
            "**ROC-AUC**\n\n"
            "Measures how well the model separates "
            "churners from non-churners."
        )


# ============================================================
# CUSTOMER DATA
# ============================================================

elif page == "Customer Data":

    st.header("👥 Customer Data")

    st.caption(
        "Explore the dataset used by ChurnIQ."
    )


    # ========================================================
    # SEARCH
    # ========================================================

    if "customerID" in data.columns:

        search = st.text_input(
            "🔎 Search Customer ID",
            key="customer_search"
        )

    else:

        search = ""


    display_data = data.copy()


    if (
        search
        and "customerID" in display_data.columns
    ):

        display_data = display_data[
            display_data[
                "customerID"
            ]
            .astype(str)
            .str.contains(
                search,
                case=False,
                na=False
            )
        ]


    # ========================================================
    # DATASET KPIs
    # ========================================================

    col1, col2, col3 = st.columns(3)


    with col1:

        st.metric(
            "Customers",
            f"{len(display_data):,}"
        )


    with col2:

        st.metric(
            "Features",
            f"{data.shape[1]:,}"
        )


    with col3:

        filtered_churn = (
            display_data["Churn"]
            .astype(str)
            .str.strip()
            .eq("Yes")
            .sum()
        )


        st.metric(
            "Churned",
            f"{filtered_churn:,}"
        )


    st.markdown("---")


    # ========================================================
    # DATA TABLE
    # ========================================================

    st.dataframe(
        display_data,
        use_container_width=True,
        height=550
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "⚡ ChurnIQ — Customer Churn Prediction & Retention Analytics"
)

st.caption(
    "Machine Learning • Data Analytics • Customer Retention"
)