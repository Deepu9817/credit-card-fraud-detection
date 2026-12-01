
import hashlib

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split


# ============================================================
# CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="FraudGuard | INSE 6180",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

GREEN = "#00e6ab"
RED = "#ff647c"
YELLOW = "#ffca72"
BLUE = "#5f9cff"
BG = "#07111f"
BORDER = "#26384d"
TEXT = "#f0f5fc"
MUTED = "#94a8bf"


# ============================================================
# MODERN DARK THEME
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

.stApp {
    background:
        radial-gradient(ellipse at 5% 0%, #10312f 0%, transparent 35%),
        radial-gradient(ellipse at 95% 10%, #14274a 0%, transparent 35%),
        #07111f;
    color: #f0f5fc;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] {
    background: rgba(7,17,31,.8);
}

[data-testid="stSidebar"] {
    background: #0b1726;
    border-right: 1px solid #26384d;
}

[data-testid="stSidebar"] * {
    color: #f0f5fc;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #f0f5fc !important;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #14253a, #0e1b2b);
    border: 1px solid #26384d;
    border-radius: 16px;
    padding: 18px;
    min-height: 112px;
}

div[data-testid="stMetricLabel"] {
    color: #94a8bf !important;
}

div[data-testid="stMetricValue"] {
    color: #f0f5fc !important;
    font-family: 'Space Grotesk', sans-serif;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #26384d;
    border-radius: 16px;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: #101d2e;
    border-color: #26384d;
    border-radius: 10px;
}

.stButton > button {
    background: linear-gradient(135deg, #00e6ab, #00bd90);
    color: #041711;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    min-height: 44px;
}

.stButton > button:hover {
    background: #42f5c4;
    color: #041711;
}

.hero {
    background: linear-gradient(115deg, #102c35, #13213a 75%);
    border: 1px solid #28504f;
    border-radius: 22px;
    padding: 28px;
    margin: 10px 0 24px;
}

.eyebrow {
    color: #00e6ab;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(28px, 4vw, 42px);
    font-weight: 700;
    letter-spacing: -1.4px;
    margin: 8px 0;
}

.muted {
    color: #94a8bf;
    font-size: 13px;
    line-height: 1.6;
}

.section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 21px;
    font-weight: 700;
    margin-bottom: 5px;
}

.status-pill {
    display: inline-block;
    padding: 7px 12px;
    border: 1px solid #286455;
    background: #10392f;
    color: #00e6ab;
    border-radius: 100px;
    font-size: 12px;
    font-weight: 700;
}

hr {
    border-color: #26384d;
}

#MainMenu, footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# LOAD DATA, SPLIT DATA, TRAIN AND TUNE
# ============================================================
@st.cache_resource
def build_system():
    data = pd.read_csv("creditcard.csv")

    X = data.drop(columns=["Class"])
    y = data["Class"]

    # First reserve 20% for final testing.
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # Divide the remaining 80% into 60% training and 20% validation.
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=0.25,
        random_state=43,
        stratify=y_trainval,
    )

    model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    # Choose a threshold using validation data only.
    val_prob = model.predict_proba(X_val)[:, 1]

    precision, recall, thresholds = precision_recall_curve(
        y_val, val_prob
    )

    target_recall = 0.90

    eligible = np.where(recall[:-1] >= target_recall)[0]

    if len(eligible):
        # Among thresholds achieving target recall, prefer the
        # threshold with the highest precision.
        best_idx = eligible[
            np.argmax(precision[:-1][eligible])
        ]
        tuned_threshold = float(thresholds[best_idx])
    else:
        # Fallback: maximize F2, which gives more weight to recall.
        best_score = -1
        tuned_threshold = 0.5

        for threshold in thresholds:
            pred = (val_prob >= threshold).astype(int)
            p = precision_score(y_val, pred, zero_division=0)
            r = recall_score(y_val, pred, zero_division=0)

            denominator = 4 * p + r
            f2 = (
                5 * p * r / denominator
                if denominator > 0
                else 0
            )

            if f2 > best_score:
                best_score = f2
                tuned_threshold = float(threshold)

    # Keep the validation-tuned threshold fixed for final test evaluation.
    test_prob = model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= tuned_threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, test_pred, labels=[0, 1]
    ).ravel()

    metrics = {
        "precision": precision_score(
            y_test, test_pred, zero_division=0
        ),
        "recall": recall_score(
            y_test, test_pred, zero_division=0
        ),
        "f1": f1_score(
            y_test, test_pred, zero_division=0
        ),
        "average_precision": average_precision_score(
            y_test, test_prob
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    evaluation = pd.DataFrame(
        {
            "Actual": y_test.to_numpy(),
            "Probability": test_prob,
            "Prediction": test_pred,
        },
        index=X_test.index,
    )

    return {
        "data": data,
        "model": model,
        "X_test": X_test,
        "y_test": y_test,
        "evaluation": evaluation,
        "metrics": metrics,
        "threshold": tuned_threshold,
        "train_count": len(X_train),
        "validation_count": len(X_val),
        "test_count": len(X_test),
    }


# ============================================================
# PLOT HELPERS
# ============================================================
def style_chart(fig, height=320):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="DM Sans, sans-serif",
            color=MUTED,
            size=12,
        ),
        margin=dict(l=15, r=15, t=40, b=15),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0,
        ),
        xaxis=dict(gridcolor=BORDER),
        yaxis=dict(gridcolor=BORDER),
    )
    return fig


def heading(title, subtitle=None):
    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True,
    )

    if subtitle:
        st.markdown(
            f'<div class="muted">{subtitle}</div>',
            unsafe_allow_html=True,
        )


# ============================================================
# INITIALIZE
# ============================================================
with st.spinner(
    "Preparing the dataset, training Random Forest, and tuning its threshold..."
):
    system = build_system()

data = system["data"]
model = system["model"]
X_test = system["X_test"]
y_test = system["y_test"]
evaluation = system["evaluation"]
metrics = system["metrics"]
tuned_threshold = system["threshold"]

chart_config = {"displayModeBar": False, "responsive": True}


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("## 🛡️ FraudGuard")

    st.markdown(
        '<span class="status-pill">● MODEL READY</span>',
        unsafe_allow_html=True,
    )

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Transaction Analyzer",
            "Model Performance",
            "Privacy Lab",
        ],
    )

    st.markdown("---")
    st.caption("INSE 6180 · Project")
    st.caption("Credit Card Fraud Detection")
    st.caption("By: Deepanshu (40356501)")
    st.caption("& Ujjawal (40354349)")


# ============================================================
# HERO
# ============================================================
st.markdown("""
<div class="hero">
    <div class="eyebrow">INSE 6180 / SECURITY ANALYTICS</div>
    <div class="hero-title">Fraud intelligence, visualized.</div>
    <div style="color:#a7bdd0;max-width:750px">
        Explore transaction risk, inspect model errors, and demonstrate
        a privacy-aware fraud detection workflow.
    </div>
    <br>
    <span class="status-pill">● RANDOM FOREST</span>
</div>
""", unsafe_allow_html=True)


# ============================================================
# OVERVIEW
# ============================================================
if page == "Overview":
    total = len(data)
    fraud_count = int(data["Class"].sum())

    a, b, c, d = st.columns(4)

    a.metric("Transactions", f"{total:,}")
    b.metric("Known fraud cases", f"{fraud_count:,}")
    c.metric("Fraud prevalence", f"{data['Class'].mean():.3%}")
    d.metric("Test F1-score", f"{metrics['f1']:.3f}")

    left, right = st.columns([1, 1.4], gap="large")

    with left:
        with st.container(border=True):
            heading(
                "Transaction composition",
                "Legitimate versus fraudulent records",
            )

            counts = data["Class"].value_counts()

            fig = go.Figure(go.Pie(
                labels=["Legitimate", "Fraud"],
                values=[
                    int(counts.get(0, 0)),
                    int(counts.get(1, 0)),
                ],
                hole=0.72,
                marker=dict(
                    colors=[GREEN, RED],
                    line=dict(color="#101d2e", width=3),
                ),
                textinfo="none",
            ))

            fig.add_annotation(
                text=f"<b>{total:,}</b><br>TOTAL",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=21, color=TEXT),
            )

            fig.update_layout(
                height=310,
                paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=10, r=10, t=10, b=20),
                legend=dict(orientation="h", y=-0.1),
            )

            st.plotly_chart(
                fig, use_container_width=True, config=chart_config
            )

    with right:
        with st.container(border=True):
            heading(
                "Fraud probability distribution",
                "Predictions on held-out test transactions",
            )

            sample = evaluation.sample(
                min(3000, len(evaluation)),
                random_state=42,
            ).copy()

            sample["Actual label"] = sample["Actual"].map(
                {0: "Legitimate", 1: "Fraud"}
            )

            fig = px.histogram(
                sample,
                x="Probability",
                color="Actual label",
                nbins=40,
                barmode="overlay",
                opacity=0.78,
                color_discrete_map={
                    "Legitimate": GREEN,
                    "Fraud": RED,
                },
            )

            fig.update_xaxes(tickformat=".0%")
            style_chart(fig, 310)

            st.plotly_chart(
                fig, use_container_width=True, config=chart_config
            )

    with st.container(border=True):
        heading(
            "Final test results",
            "Threshold selected on validation data before test evaluation",
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Precision", f"{metrics['precision']:.1%}")
        c2.metric("Recall", f"{metrics['recall']:.1%}")
        c3.metric("F1-score", f"{metrics['f1']:.3f}")
        c4.metric("Average precision", f"{metrics['average_precision']:.4f}")

        st.caption(
            f"Training: {system['train_count']:,} · "
            f"Validation: {system['validation_count']:,} · "
            f"Test: {system['test_count']:,} · "
            f"Selected threshold: {tuned_threshold:.4f}"
        )


# ============================================================
# TRANSACTION ANALYZER
# ============================================================
elif page == "Transaction Analyzer":
    heading(
        "Transaction analyzer",
        "Inspect real held-out transactions and understand model decisions.",
    )

    st.info(
        f"The threshold was selected using validation data to target "
        f"at least 90% recall where possible. Current selected threshold: "
        f"{tuned_threshold:.2%}. You can adjust the decision thresholds "
        f"below for demonstration."
    )

    default_low = min(0.10, tuned_threshold / 2)
    default_low = max(0.0, default_low)

    low_threshold = st.slider(
        "Approve below this probability",
        min_value=0.0,
        max_value=0.50,
        value=float(round(default_low, 3)),
        step=0.001,
        format="%.3f",
    )

    min_high = min(1.0, low_threshold + 0.001)
    default_high = max(tuned_threshold, min_high)
    default_high = min(1.0, default_high)

    high_threshold = st.slider(
        "Block at or above this probability",
        min_value=float(min_high),
        max_value=1.0,
        value=float(round(default_high, 3)),
        step=0.001,
        format="%.3f",
    )

    group = st.selectbox(
        "Transaction group",
        [
            "All test transactions",
            "Known fraud — all",
            "Known fraud — detected",
            "Known fraud — missed",
            "Legitimate transactions",
        ],
    )

    fraud_mask = y_test == 1
    test_risks = evaluation["Probability"]

    if group == "All test transactions":
        candidates = X_test.index

    elif group == "Known fraud — all":
        candidates = X_test.index[fraud_mask]

    elif group == "Known fraud — detected":
        candidates = X_test.index[
            fraud_mask & (test_risks >= high_threshold)
        ]

    elif group == "Known fraud — missed":
        candidates = X_test.index[
            fraud_mask & (test_risks < high_threshold)
        ]

    else:
        candidates = X_test.index[~fraud_mask]

    if len(candidates) == 0:
        st.warning(
            "No transactions match this filter. "
            "Try a different group or adjust the block threshold."
        )
        st.stop()

    selected_index = st.selectbox(
        "Choose a transaction",
        options=list(candidates),
        format_func=lambda idx: (
            f"#{idx} · ${X_test.loc[idx, 'Amount']:,.2f} · "
            f"Risk {test_risks.loc[idx]:.2%} · "
            f"{'FRAUD' if y_test.loc[idx] == 1 else 'LEGITIMATE'}"
        ),
    )

    selected_row = X_test.loc[[selected_index]]
    risk = float(test_risks.loc[selected_index])
    actual_class = int(y_test.loc[selected_index])

    a, b, c = st.columns(3)

    a.metric(
        "Transaction amount",
        f"${selected_row['Amount'].iloc[0]:,.2f}",
    )
    b.metric(
        "Elapsed dataset time",
        f"{selected_row['Time'].iloc[0]:,.0f} sec",
    )
    c.metric("Transaction ID", str(selected_index))

    if st.button(
        "⚡ Analyze transaction",
        type="primary",
        use_container_width=True,
    ):
        if risk < low_threshold:
            decision = "APPROVE"
            color = GREEN
            explanation = "Low estimated risk."
        elif risk < high_threshold:
            decision = "VERIFY"
            color = YELLOW
            explanation = "Uncertain risk; additional verification is suggested."
        else:
            decision = "BLOCK"
            color = RED
            explanation = "Estimated risk exceeds the blocking threshold."

        left, right = st.columns(2, gap="large")

        with left:
            with st.container(border=True):
                heading("Risk assessment")

                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=risk * 100,
                    number={
                        "suffix": "%",
                        "font": {"size": 38, "color": TEXT},
                    },
                    title={
                        "text": "ESTIMATED FRAUD PROBABILITY",
                        "font": {"size": 12, "color": MUTED},
                    },
                    gauge={
                        "axis": {
                            "range": [0, 100],
                            "ticksuffix": "%",
                        },
                        "bar": {"color": color, "thickness": 0.24},
                        "bgcolor": "#101d2e",
                        "borderwidth": 0,
                        "steps": [
                            {
                                "range": [0, low_threshold * 100],
                                "color": "#123c36",
                            },
                            {
                                "range": [
                                    low_threshold * 100,
                                    high_threshold * 100,
                                ],
                                "color": "#453824",
                            },
                            {
                                "range": [
                                    high_threshold * 100,
                                    100,
                                ],
                                "color": "#452631",
                            },
                        ],
                    },
                ))

                fig.update_layout(
                    height=300,
                    paper_bgcolor="rgba(0,0,0,0)",
                    margin=dict(l=15, r=15, t=55, b=10),
                )

                st.plotly_chart(
                    fig, use_container_width=True, config=chart_config
                )

        with right:
            with st.container(border=True):
                heading("Suggested action")

                st.markdown(
                    f"""
                    <div style="
                        border:1px solid {color};
                        background:{color}15;
                        border-radius:16px;
                        padding:28px 20px;
                        text-align:center;
                        margin:15px 0;
                    ">
                        <div style="color:{color};font-size:13px;
                        letter-spacing:2px;font-weight:700">
                            RISK DECISION
                        </div>
                        <div style="color:{color};font-size:36px;
                        font-weight:700;margin:12px 0">
                            {decision}
                        </div>
                        <div style="color:#b6c7d9;font-size:14px">
                            {explanation}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                actual_label = (
                    "FRAUD" if actual_class == 1 else "LEGITIMATE"
                )

                st.write(f"**Known dataset label:** {actual_label}")

                if actual_class == 1 and decision == "BLOCK":
                    st.success(
                        "Correctly flagged fraud under the current policy."
                    )
                elif actual_class == 1 and decision != "BLOCK":
                    st.error(
                        "False negative: this known fraud case was not blocked."
                    )
                elif actual_class == 0 and decision == "BLOCK":
                    st.warning(
                        "False positive: a legitimate transaction was blocked."
                    )
                elif decision == "VERIFY":
                    st.info(
                        "Verification is recommended for this intermediate-risk case."
                    )
                else:
                    st.success(
                        "This legitimate transaction is below the approval threshold."
                    )

                st.caption(
                    "Ground-truth labels are shown for retrospective academic "
                    "evaluation only; they are not known in live transactions."
                )

    with st.container(border=True):
        heading(
            "Detection trade-off",
            "Metrics on the entire held-out test set at your selected thresholds",
        )

        test_pred = np.where(
            test_risks < low_threshold,
            0,
            np.where(test_risks >= high_threshold, 1, 2),
        )

        # VERIFY is not treated as BLOCK for these counts.
        # This chart shows how many transactions receive each action.
        actions = pd.Series(test_pred).map(
            {0: "APPROVE", 1: "BLOCK", 2: "VERIFY"}
        ).value_counts()

        fig = px.bar(
            x=actions.index,
            y=actions.values,
            color=actions.index,
            color_discrete_map={
                "APPROVE": GREEN,
                "VERIFY": YELLOW,
                "BLOCK": RED,
            },
            text=actions.values,
        )

        fig.update_layout(
            xaxis_title="Decision",
            yaxis_title="Number of transactions",
            showlegend=False,
        )
        style_chart(fig, 300)

        st.plotly_chart(
            fig, use_container_width=True, config=chart_config
        )

        st.caption(
            "These are policy action counts, not a substitute for separately "
            "reporting false positives and missed fraud at a specified threshold."
        )


# ============================================================
# MODEL PERFORMANCE
# ============================================================
elif page == "Model Performance":
    heading(
        "Model performance",
        "Evaluation uses a held-out test set that was not used to tune the threshold.",
    )

    a, b, c, d = st.columns(4)

    a.metric("Precision", f"{metrics['precision']:.1%}")
    b.metric("Recall", f"{metrics['recall']:.1%}")
    c.metric("F1-score", f"{metrics['f1']:.3f}")
    d.metric("Average precision", f"{metrics['average_precision']:.4f}")

    st.write("")

    with st.container(border=True):
        heading("Confusion matrix")

        predicted = (
            evaluation["Probability"] >= tuned_threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test, predicted, labels=[0, 1]
        ).ravel()

        fig = go.Figure(go.Heatmap(
            z=[[tn, fp], [fn, tp]],
            x=["Predicted legitimate", "Predicted fraud"],
            y=["Actually legitimate", "Actually fraud"],
            colorscale=[
                [0, "#132338"],
                [0.5, "#126a5b"],
                [1, GREEN],
            ],
            text=[
                [f"{tn:,}", f"{fp:,}"],
                [f"{fn:,}", f"{tp:,}"],
            ],
            texttemplate="%{text}",
            textfont={"size": 18, "color": TEXT},
            showscale=False,
        ))

        style_chart(fig, 320)
        st.plotly_chart(
            fig, use_container_width=True, config=chart_config
        )

        st.caption(
            f"Threshold used: {tuned_threshold:.4f}. "
            "The threshold was chosen using validation data, not test labels."
        )

    with st.container(border=True):
        heading("Precision-recall curve")

        precision, recall, _ = precision_recall_curve(
            y_test,
            evaluation["Probability"],
        )

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=recall,
            y=precision,
            mode="lines",
            name="Random Forest",
            line=dict(color=GREEN, width=3),
            fill="tozeroy",
            fillcolor="rgba(0,230,171,0.10)",
        ))

        fig.update_layout(
            xaxis_title="Recall",
            yaxis_title="Precision",
            xaxis=dict(range=[0, 1], gridcolor=BORDER),
            yaxis=dict(range=[0, 1], gridcolor=BORDER),
        )

        style_chart(fig, 340)
        st.plotly_chart(
            fig, use_container_width=True, config=chart_config
        )

    with st.container(border=True):
        heading("Evaluation details")

        summary = pd.DataFrame([
            {"Metric": "True positives", "Value": tp},
            {"Metric": "False positives", "Value": fp},
            {"Metric": "False negatives", "Value": fn},
            {"Metric": "True negatives", "Value": tn},
            {
                "Metric": "Selected validation threshold",
                "Value": round(tuned_threshold, 5),
            },
            {
                "Metric": "Validation target recall",
                "Value": "90% where achievable",
            },
        ])

        st.dataframe(summary, hide_index=True, use_container_width=True)


# ============================================================
# PRIVACY LAB
# ============================================================
elif page == "Privacy Lab":
    heading(
        "Privacy lab",
        "A demonstration of pseudonymization and its limitations.",
    )

    with st.container(border=True):
        heading("Transaction reference pseudonymization")

        transaction_id = st.text_input(
            "Sample transaction reference",
            value="TX-1001",
        )

        masked = hashlib.sha256(
            transaction_id.encode()
        ).hexdigest()[:12]

        left, right = st.columns(2)

        with left:
            st.markdown("**Original reference**")
            st.code(transaction_id)

        with right:
            st.markdown("**Pseudonymous reference**")
            st.code(masked)

        st.caption(
            "Hashing produces a pseudonymous reference. It is not encryption "
            "and does not guarantee anonymity."
        )

    with st.container(border=True):
        heading("Benchmark dataset privacy facts")

        a, b, c = st.columns(3)
        a.metric("Names", "Not present")
        b.metric("Card numbers", "Not present")
        c.metric("PCA features", "V1–V28")

        st.write(
            "The public benchmark already uses transformed numerical features "
            "and does not contain direct cardholder names or card numbers. "
            "This lab demonstrates pseudonymization with a sample reference; "
            "it does not claim that real customer identities were anonymized."
        )


# ============================================================
# FOOTER
# ============================================================
st.markdown("---")

st.markdown(
    '<div style="text-align:center;color:#71859c;font-size:12px">'
    'FRAUDGUARD · INSE 6180 · ACADEMIC PROTOTYPE'
    '</div>',
    unsafe_allow_html=True,
)
