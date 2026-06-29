import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
from pathlib import Path
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score, precision_recall_curve
from scipy.stats import ks_2samp

st.set_page_config(page_title="Credit Uncertainty", page_icon="🏦", layout="wide")

BASE = Path(__file__).parent.parent / 'data' / 'processed'

@st.cache_data
def load_data():
    with open(BASE / 'splits.pkl', 'rb') as f:
        X_train, X_test, y_train, y_test = pickle.load(f)
    with open(BASE / 'calibrated_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open(BASE / 'thresholds.pkl', 'rb') as f:
        thresholds = pickle.load(f)
    with open(BASE / 'results_df.pkl', 'rb') as f:
        results_df = pickle.load(f)
    shap_values = np.load(BASE / 'shap_values.npy')
    return X_test, y_test, model, thresholds, results_df, shap_values

X_test, y_test, model, thresholds, results_df, shap_values = load_data()
proba = model.predict_proba(X_test)[:, 1]

def apply_three_zones(p, low, high):
    if p < low:
        return 'APPROVE', '✅', 'green'
    elif p > high:
        return 'REJECT', '❌', 'red'
    else:
        return 'REVIEW', '⚠️', 'orange'

LOW = thresholds['low']
HIGH = thresholds['high']

tab1, tab2, tab3 = st.tabs([
    "Model Comparison",
    "Application Analyzer",
    "Monitoring"
])

with tab1:
    st.title("Model Comparison")
    st.markdown("Five models, honest comparison on metrics that matter with class imbalance.")

    st.dataframe(
        results_df.style
            .highlight_max(axis=0, color='#c8f7c5')
            .highlight_min(subset=['Brier'], axis=0, color='#c8f7c5')
            .format("{:.4f}"),
        use_container_width=True
    )

    st.info("""
    ROC-AUC: Overall class separation quality.
    PR-AUC: More important with severe imbalance (6.7% defaults).
    Brier Score: Probability calibration quality (lower = better).
    F1: Balance of precision and recall at threshold 0.5.
    """)

    col1, col2 = st.columns(2)

    with open(BASE.parent.parent / 'data' / 'processed' / 'trained_models.pkl', 'rb') as f:
        trained_models = pickle.load(f)

    fig_roc = go.Figure()
    fig_pr = go.Figure()

    for name, m in trained_models.items():
        p = m.predict_proba(X_test)[:, 1]

        fpr, tpr, _ = roc_curve(y_test, p)
        auc = roc_auc_score(y_test, p)
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, name=f'{name} ({auc:.3f})'))

        precision, recall, _ = precision_recall_curve(y_test, p)
        pr_auc = average_precision_score(y_test, p)
        fig_pr.add_trace(go.Scatter(x=recall, y=precision, name=f'{name} ({pr_auc:.3f})'))

    fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], line=dict(dash='dash', color='gray'),
                                  showlegend=False))
    fig_roc.update_layout(title='ROC Curve', xaxis_title='FPR', yaxis_title='TPR',
                           height=380, template='plotly_white')

    fig_pr.update_layout(title='Precision-Recall Curve', xaxis_title='Recall',
                          yaxis_title='Precision', height=380, template='plotly_white')

    col1.plotly_chart(fig_roc, use_container_width=True)
    col2.plotly_chart(fig_pr, use_container_width=True)

with tab2:
    st.title("Application Analyzer")
    st.markdown("Select an application and see the model's decision with explanation.")

    col_left, col_right = st.columns([1, 2])

    with col_left:
        idx = st.slider("Application Index", 0, len(X_test)-1, 0)

        p = proba[idx]
        decision, emoji, color = apply_three_zones(p, LOW, HIGH)
        true_label = y_test.iloc[idx]

        st.metric("Default Probability", f"{p:.3f}")
        st.metric("Actual Outcome",
                  "DEFAULT" if true_label == 1 else "NO DEFAULT")

        st.markdown(
            f"<div style='background:{color};padding:16px;border-radius:8px;"
            f"text-align:center;color:white;font-size:24px;font-weight:bold'>"
            f"{emoji} {decision}</div>",
            unsafe_allow_html=True
        )

        st.caption(f"Thresholds: approve < {LOW:.2f} < review < {HIGH:.2f} < reject")

        st.subheader("Application Parameters")
        applicant = X_test.iloc[idx]
        st.dataframe(
            applicant.to_frame('Value').round(2),
            use_container_width=True
        )

    with col_right:
        st.subheader("Why this decision? (SHAP)")

        sv = shap_values[idx]
        shap_df = pd.DataFrame({
            'feature': X_test.columns,
            'shap_value': sv,
            'feature_value': X_test.iloc[idx].values
        }).sort_values('shap_value', key=abs, ascending=False).head(10)

        bar_colors = ['#ef5350' if v > 0 else '#42a5f5' for v in shap_df['shap_value']]

        fig_shap = go.Figure(go.Bar(
            x=shap_df['shap_value'],
            y=shap_df['feature'],
            orientation='h',
            marker_color=bar_colors,
            text=[f"{v:.2f}" for v in shap_df['feature_value']],
            textposition='outside'
        ))
        fig_shap.update_layout(
            title='Red = increases default risk | Blue = reduces',
            xaxis_title='SHAP value',
            height=420,
            template='plotly_white'
        )
        st.plotly_chart(fig_shap, use_container_width=True)

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=p,
            title={'text': "Default Probability"},
            gauge={
                'axis': {'range': [0, 1]},
                'bar': {'color': color},
                'steps': [
                    {'range': [0, LOW], 'color': '#c8f7c5'},
                    {'range': [LOW, HIGH], 'color': '#fff3cd'},
                    {'range': [HIGH, 1], 'color': '#f7c5c5'},
                ],
                'threshold': {
                    'line': {'color': 'black', 'width': 3},
                    'thickness': 0.8,
                    'value': p
                }
            }
        ))
        fig_gauge.update_layout(height=250)
        st.plotly_chart(fig_gauge, use_container_width=True)

with tab3:
    st.title("Model Monitoring")
    st.markdown("Key quality and stability metrics for the model.")

    from sklearn.metrics import brier_score_loss, average_precision_score

    def compute_psi(expected, actual, buckets=10):
        bp = np.quantile(expected, np.linspace(0, 1, buckets+1))
        bp[0] -= 1e-10
        bp[-1] += 1e-10
        ep = np.histogram(expected, bins=bp)[0] / len(expected)
        ap = np.histogram(actual, bins=bp)[0] / len(actual)
        ep = np.where(ep==0, 1e-10, ep)
        ap = np.where(ap==0, 1e-10, ap)
        return float(np.sum((ap-ep)*np.log(ap/ep)))

    n = len(proba)
    psi = compute_psi(proba[:n//2], proba[n//2:])
    ks, _ = ks_2samp(proba[y_test==1], proba[y_test==0])
    auc = roc_auc_score(y_test, proba)
    pr_auc = average_precision_score(y_test, proba)
    brier = brier_score_loss(y_test, proba)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("ROC-AUC", f"{auc:.4f}")
    col2.metric("PR-AUC", f"{pr_auc:.4f}")
    col3.metric("Brier", f"{brier:.4f}")
    col4.metric("KS", f"{ks:.4f}",
                delta="good" if ks > 0.3 else "weak")
    col5.metric("PSI", f"{psi:.4f}",
                delta="stable" if psi < 0.1 else "drift",
                delta_color="normal" if psi < 0.1 else "inverse")

    st.divider()

    fig_dist = go.Figure()
    fig_dist.add_trace(go.Histogram(
        x=proba[y_test.values==0], name='No Default',
        opacity=0.65, nbinsx=40, marker_color='#42a5f5'
    ))
    fig_dist.add_trace(go.Histogram(
        x=proba[y_test.values==1], name='Default',
        opacity=0.65, nbinsx=40, marker_color='#ef5350'
    ))
    fig_dist.add_vline(x=LOW, line_dash='dash', line_color='green',
                        annotation_text=f'low={LOW}')
    fig_dist.add_vline(x=HIGH, line_dash='dash', line_color='red',
                        annotation_text=f'high={HIGH}')
    fig_dist.update_layout(
        barmode='overlay',
        title=f'Score Distribution | KS = {ks:.3f}',
        xaxis_title='Predicted probability of default',
        yaxis_title='Count',
        height=380, template='plotly_white'
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    sorted_idx = np.argsort(proba)[::-1]
    sorted_y = y_test.values[sorted_idx]
    cumulative_hits = np.cumsum(sorted_y)
    total_defaults = sorted_y.sum()
    pct_pop = np.arange(1, len(sorted_y)+1) / len(sorted_y)
    lift = (cumulative_hits/total_defaults) / pct_pop

    fig_lift = go.Figure()
    fig_lift.add_trace(go.Scatter(
        x=pct_pop*100, y=lift,
        name='Model lift', line=dict(color='steelblue', width=2)
    ))
    fig_lift.add_hline(y=1, line_dash='dash', line_color='gray',
                        annotation_text='Random baseline')
    fig_lift.update_layout(
        title=f'Lift Curve | Lift@10% = {lift[int(0.1*len(lift))]:.2f}x',
        xaxis_title='Applications (by decreasing risk)',
        yaxis_title='Lift',
        height=350, template='plotly_white'
    )
    st.plotly_chart(fig_lift, use_container_width=True)