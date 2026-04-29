import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px

# إعدادات الصفحة
st.set_page_config(page_title="Student Performance Predictor", layout="wide")

@st.cache_resource
def load_assets():
    model = joblib.load('student_model.pkl')
    scaler = joblib.load('scaler.pkl')
    selector = joblib.load('selector.pkl')
    return model, scaler, selector

try:
    model, scaler, selector = load_assets()
except Exception as e:
    st.error("⚠️ Error loading model files. Please run main.py first.")
    st.stop()

st.title("🎓 Student Performance Prediction System")
st.markdown("---")

col1, col2 = st.columns([1, 2])

with col1:
    st.header("📋 Student Data Input")
    
    study_hours = st.number_input("Study Hours per Week", min_value=0.0, max_value=100.0, value=60.0, step=1.0)
    attendance = st.number_input("Attendance Rate (%)", min_value=0.0, max_value=100.0, value=75.0, step=1.0)
    prev_grades = st.number_input("Previous Grades", min_value=0.0, max_value=100.0, value=60.0, step=1.0)
    
    st.subheader("Additional Details")
    extracurricular = st.selectbox("Participation in Extracurricular Activities", ["No", "Yes"])
    parent_edu = st.selectbox("Parent Education Level", ["High School", "Associate's Degree", "Bachelor's Degree", "Master's Degree"])
    
    st.markdown("<br>", unsafe_allow_html=True)
    predict_button = st.button("Predict Performance", type="primary", use_container_width=True)

with col2:
    if predict_button:
        input_data = pd.DataFrame({
            'Study Hours per Week': [study_hours],
            'Attendance Rate': [attendance],
            'Previous Grades': [prev_grades],
            'Participation in Extracurricular Activities': [1 if extracurricular == "Yes" else 0],
            'Parent Education Level': [0], 
            'Engagement_Score': [study_hours * attendance]
        })

        input_scaled = scaler.transform(input_data)
        input_reduced = selector.transform(input_scaled)
        prediction = model.predict(input_reduced)[0]
        proba = model.predict_proba(input_reduced)[0][1]

        st.header("📊 Prediction & Analysis")
        
        # رسالة النتيجة
        if prediction == 1:
            st.success("### Result: PASSED ✅")
            color_theme = "#00CC96" # أخضر للنجاح
        else:
            st.error("### Result: FAILED ❌")
            color_theme = "#EF553B" # أحمر للسقوط

        # ==========================================
        # 1. الجراف بتاع نسبة النجاح (عداد فخم بأرقام ضخمة)
        # ==========================================
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = proba * 100,
            number = {'suffix': "%", 'font': {'size': 60, 'color': color_theme}}, # الرقم هنا بقى ضخم وملون
            title = {'text': "Probability of Passing", 'font': {'size': 24}},
            gauge = {
                'axis': {'range': [0, 100], 'tickwidth': 2},
                'bar': {'color': color_theme, 'thickness': 0.8},
                'bgcolor': "rgba(0,0,0,0)",
                'borderwidth': 1,
                'bordercolor': "gray",
                'steps': [
                    {'range': [0, 50], 'color': "rgba(239, 85, 59, 0.2)"},
                    {'range': [50, 100], 'color': "rgba(0, 204, 150, 0.2)"}]
            }
        ))
        fig_gauge.update_layout(height=400, margin=dict(l=10, r=10, t=50, b=10))
        # theme="streamlit" بتخليه يظبط الألوان لوحده على الشاشة البيضا أو السودة
        st.plotly_chart(fig_gauge, use_container_width=True, theme="streamlit")

        # ==========================================
        # 2. الرسم البياني للمقارنة (واضح والأرقام مكتوبة فوق العواميد)
        # ==========================================
        comparison_df = pd.DataFrame({
            'Metrics': ['Study Hours', 'Attendance Rate', 'Previous Grades'],
            'Student': [study_hours, attendance, prev_grades],
            'Class Average': [30, 70, 65]
        })
        
        df_melted = comparison_df.melt(id_vars='Metrics', var_name='Type', value_name='Value')

        fig_bar = px.bar(df_melted, x='Metrics', y='Value', color='Type', barmode='group',
                         text='Value', # إجبار الكود إنه يكتب القيمة على العمود
                         title="📈 Student vs. Class Averages",
                         color_discrete_map={'Student': color_theme, 'Class Average': '#4A90E2'})
        
        # تظبيط شكل الأرقام اللي فوق العواميد عشان تبان
        fig_bar.update_traces(texttemplate='%{text:.1f}', textposition="outside", textfont_size=18, textfont_color="black")
        
        fig_bar.update_layout(
            height=550, # رسمة أطول
            yaxis_range=[0, 110], # مساحة فاضية فوق عشان الأرقام متتقصش
            xaxis_title="",
            yaxis_title="Scores / Hours",
            legend_title="",
            font=dict(size=16)
        )
        st.plotly_chart(fig_bar, use_container_width=True, theme="streamlit")
        
    else:
        st.info("👈 Please enter the student data on the left and click 'Predict Performance' to view the analysis.")