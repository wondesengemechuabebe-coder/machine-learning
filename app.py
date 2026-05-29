import streamlit as st
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score

# --- 1. CONFIGURATION ---
st.set_page_config(page_title="COVID-19 AI Pro Dashboard", layout="wide", page_icon="🏥")

# --- 2. AUTHENTICATION ---
if 'auth' not in st.session_state:
    st.session_state['auth'] = False

# --- 3. CUSTOM CSS ---
st.markdown("""
    <style>
        .stApp { background-color: #f4f7f6; }
        h1, h2, h3, h4, p, label { color: #004d40 !important; }
        .metric-container { display: flex; justify-content: space-around; margin-bottom: 25px; }
        .metric-card {
            background: white; padding: 25px; border-radius: 15px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.05);
            border-left: 8px solid #004d40; text-align: center; width: 30%;
        }
        .chart-box {
            background: white; padding: 20px; border-radius: 20px;
            box-shadow: 0 10px 25px rgba(0,0,0,0.07); margin-bottom: 25px;
        }
        [data-testid="stSidebar"] { background-color: #004d40; }
        [data-testid="stSidebar"] * { color: white !important; }
    </style>
""", unsafe_allow_html=True)

# --- 4. LOGIN PAGE ---
if not st.session_state['auth']:
    st.markdown("<h1 style='text-align: center;'>🏥 COVID-19 AI DIAGNOSTIC PRO</h1>", unsafe_allow_html=True)
    _, col2, _ = st.columns([1, 1.5, 1])
    with col2:
        st.markdown('<div class="chart-box" style="text-align: center;">', unsafe_allow_html=True)
        img_url = "https://www.un.org/sites/un2.un.org/files/styles/large-article-image-style-16-9/public/field/image/2020/04/womandoctor.jpg"
        st.image(img_url, use_container_width=True)
        st.markdown("<h3>🔐 Staff Login </h3>", unsafe_allow_html=True)
        username = st.text_input("Username", value="admin")
        password = st.text_input("Password", type="password")
        if st.button("🚀 ACCESS DASHBOARD", use_container_width=True):
            if username == "admin" and password == "1234":
                st.session_state['auth'] = True
                st.rerun()
            else:
                st.error("የገቡት መረጃ ትክክል አይደለም")
        st.markdown('</div>', unsafe_allow_html=True)

# --- 5. MAIN DASHBOARD ---
else:
    if os.path.exists('Covid Dataset.csv'):
        df = pd.read_csv('Covid Dataset.csv')
        df_clean = df.replace({'Yes': 1, 'No': 0}).fillna(0)
        X = df_clean.drop('COVID-19', axis=1)
        y = df_clean['COVID-19'].astype(int)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Models
        dt_model = DecisionTreeClassifier().fit(X_train, y_train)
        dl_model = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=500).fit(X_train, y_train)

        # Accuracy Calculations for Analytics
        y_pred = dl_model.predict(X_test)
        acc = accuracy_score(y_test, y_pred) * 100

        # --- SIDEBAR METRICS ---
        st.sidebar.title("👨‍⚕️ Admin Panel")
        st.sidebar.markdown("---")
        st.sidebar.subheader("📈 Live Metrics")
        st.sidebar.write(f"Total Cases: **{len(df):,}**")
        pos_count = df_clean['COVID-19'].sum()
        st.sidebar.write(f"Positivity Rate: **{(pos_count/len(df)*100):.1f}%**")
        st.sidebar.write(f"Model Accuracy: **{acc:.1f}%**")
        st.sidebar.markdown("---")

        page = st.sidebar.radio("Navigation", ["🩺 Real-time Diagnosis", "📊 Analytics Dashboard", "🗂️ View Raw Data"])
        
        if st.sidebar.button("🚪 Logout", use_container_width=True):
            st.session_state['auth'] = False
            st.rerun()

        if page == "🩺 Real-time Diagnosis":
            st.markdown("<h1>🩺 Patient Diagnosis Engine</h1>", unsafe_allow_html=True)
            col_form, col_res = st.columns([1.8, 1.2])
            
            with col_form:
                st.markdown('<div class="chart-box">', unsafe_allow_html=True)
                model_type = st.segmented_control("Select AI Engine:", ["Neural Network", "Decision Tree"], default="Neural Network")
                with st.form("diagnosis_form", border=False):
                    patient_name = st.text_input("Patient Name")
                    c1, c2 = st.columns(2)
                    inputs = []
                    for i, col in enumerate(X.columns):
                        with c1 if i % 2 == 0 else c2:
                            v = st.selectbox(f"{col}?", ["No", "Yes"], key=f"diag_{col}")
                            inputs.append(1 if v == "Yes" else 0)
                    submit = st.form_submit_button("RUN DIAGNOSIS", use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            with col_res:
                if submit:
                    model = dl_model if model_type == "Neural Network" else dt_model
                    res = model.predict([inputs])[0]
                    prob = model.predict_proba([inputs])[0]
                    confidence = prob[res] * 100
                    severity_score = sum(inputs)
                    
                    st.markdown('<div class="chart-box">', unsafe_allow_html=True)
                    st.subheader("AI Analysis Report")
                    if res == 1:
                        st.error(f"🚨 RESULT: POSITIVE")
                        st.warning("⚠️ Severity: " + ("HIGH" if severity_score > 5 else "MODERATE"))
                    else:
                        st.success(f"✅ RESULT: NEGATIVE")
                    st.write(f"**AI Confidence:** {confidence:.1f}%")
                    st.progress(confidence/100)
                    st.markdown('</div>', unsafe_allow_html=True)

        elif page == "📊 Analytics Dashboard":
            st.markdown("<h1>📊 Population Health & AI Analytics</h1>", unsafe_allow_html=True)
            
            # --- ROW 1: PERFORMANCE & BAR CHART DISTRIBUTION ---
            perf_col1, perf_col2 = st.columns(2)
            with perf_col1:
                st.write("### 🧠 Model Performance (Confusion Matrix)")
                st.markdown('<div class="chart-box">', unsafe_allow_html=True)
                cm = confusion_matrix(y_test, y_pred)
                fig_cm, ax_cm = plt.subplots(figsize=(8, 5))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=ax_cm,
                            xticklabels=['Pred Negative', 'Pred Positive'],
                            yticklabels=['Actual Negative', 'Actual Positive'])
                st.pyplot(fig_cm)
                st.markdown('</div>', unsafe_allow_html=True)

            with perf_col2:
                st.write("### 📊 Outcome Class Distribution (Bar Graph)")
                st.markdown('<div class="chart-box">', unsafe_allow_html=True)
                fig_bar, ax_bar = plt.subplots(figsize=(8, 5))
                # Counting and plotting the bars
                counts = df_clean['COVID-19'].value_counts()
                sns.barplot(x=['Negative', 'Positive'], y=counts.values, palette=['#2ecc71', '#e74c3c'], ax=ax_bar)
                ax_bar.set_ylabel('Number of Patients')
                ax_bar.set_xlabel('Diagnosis Result')
                # Adding count labels on top of bars
                for i, v in enumerate(counts.values):
                    ax_bar.text(i, v + (max(counts.values)*0.01), str(v), ha='center', fontweight='bold')
                st.pyplot(fig_bar)
                st.markdown('</div>', unsafe_allow_html=True)

            # --- ROW 2: RATIOS ---
            st.write("### 📈 Additional Data Insights")
            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                st.markdown('<div class="chart-box">', unsafe_allow_html=True)
                st.write("#### COVID-19 Total Ratio (%)")
                fig1, ax1 = plt.subplots(figsize=(6, 5))
                df['COVID-19'].value_counts().plot.pie(autopct='%1.1f%%', colors=['#008080', '#ff6347'], ax=ax1)
                ax1.set_ylabel('')
                st.pyplot(fig1)
                st.markdown('</div>', unsafe_allow_html=True)

            with chart_col2:
                st.markdown('<div class="chart-box">', unsafe_allow_html=True)
                st.write("#### Detailed Symptom Prevalence")
                # Top 5 symptoms count
                symptom_sum = df_clean.drop('COVID-19', axis=1).sum().sort_values(ascending=False).head(5)
                fig_symp, ax_symp = plt.subplots(figsize=(6, 5))
                sns.barplot(x=symptom_sum.index, y=symptom_sum.values, palette="magma", ax=ax_symp)
                plt.xticks(rotation=30)
                st.pyplot(fig_symp)
                st.markdown('</div>', unsafe_allow_html=True)

        elif page == "🗂️ View Raw Data":
            st.title("Dataset Explorer")
            st.markdown('<div class="chart-box">', unsafe_allow_html=True)
            st.dataframe(df, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.error("Covid Dataset.csv ፋይል አልተገኘም!")