from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
import os
from catboost import CatBoostClassifier
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64

app = Flask(__name__)

# Initialize a placeholder for the model
model = None

# Load the trained CatBoost model
model_path = os.path.join(os.path.dirname(__file__), 'model.cbm') # Assuming you saved it as model.cbm
if os.path.exists(model_path):
    model = CatBoostClassifier()
    model.load_model(model_path)
    print("✅ Model loaded successfully!")
else:
    print(f"⚠️ Model file not found at {model_path}. The app will run without prediction capabilities.")

# Load dataset and generate visualizations
dataset_stats = {}
dataset_graphs = {}
data_path = os.path.join(os.path.dirname(__file__), 'data', 'heart.csv')
if os.path.exists(data_path):
    df = pd.read_csv(data_path)
    dataset_stats = {
        'shape': {'rows': df.shape[0], 'columns': df.shape[1]},
        'missing_values': df.isnull().sum().to_dict(),
        'duplicates': int(df.duplicated().sum()),
        'statistics': df.describe().to_dict(),
        'columns': list(df.columns),
        'data_types': df.dtypes.astype(str).to_dict()
    }
    
    # Generate dataset visualizations
    def generate_graph(plot_func):
        """Helper to convert matplotlib figures to base64"""
        try:
            fig = plot_func()
            img = io.BytesIO()
            fig.savefig(img, format='png', bbox_inches='tight', dpi=80)
            img.seek(0)
            graph_url = base64.b64encode(img.getvalue()).decode()
            plt.close(fig)
            return 'data:image/png;base64,' + graph_url
        except:
            return None
    
    def plot_output_distribution():
        fig, ax = plt.subplots(figsize=(8, 5))
        output_counts = df['output'].value_counts()
        colors = ['#28a745', '#dc3545']
        ax.bar(['Low Risk', 'High Risk'], output_counts.values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('Count', fontsize=11, fontweight='bold')
        ax.set_title('Heart Attack Risk Distribution', fontsize=13, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        for i, v in enumerate(output_counts.values):
            ax.text(i, v + 1, str(v), ha='center', fontweight='bold')
        return fig
    
    def plot_age_distribution():
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(df['age'], bins=20, color='#667eea', alpha=0.8, edgecolor='black')
        ax.set_xlabel('Age (years)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax.set_title('Age Distribution in Dataset', fontsize=13, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        return fig
    
    def plot_cholesterol_bp():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        ax1.hist(df['chol'], bins=15, color='#ff6b6b', alpha=0.8, edgecolor='black')
        ax1.set_xlabel('Cholesterol (mg/dl)', fontsize=10, fontweight='bold')
        ax1.set_ylabel('Frequency', fontsize=10, fontweight='bold')
        ax1.set_title('Cholesterol Distribution', fontsize=12, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3)
        
        ax2.hist(df['trestbps'], bins=15, color='#4ecdc4', alpha=0.8, edgecolor='black')
        ax2.set_xlabel('Resting BP (mmHg)', fontsize=10, fontweight='bold')
        ax2.set_ylabel('Frequency', fontsize=10, fontweight='bold')
        ax2.set_title('Resting Blood Pressure Distribution', fontsize=12, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
        return fig
    
    def plot_heart_rate():
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(df['thalach'], bins=20, color='#a29bfe', alpha=0.8, edgecolor='black')
        ax.set_xlabel('Max Heart Rate (bpm)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax.set_title('Maximum Heart Rate Distribution', fontsize=13, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        return fig
    
    def plot_sex_distribution():
        fig, ax = plt.subplots(figsize=(8, 5))
        sex_counts = df['sex'].value_counts()
        colors = ['#ff6b9d', '#4ecdc4']
        bars = ax.bar(['Female (0)', 'Male (1)'], sex_counts.values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('Count', fontsize=11, fontweight='bold')
        ax.set_title('Gender Distribution', fontsize=13, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        for i, (bar, v) in enumerate(zip(bars, sex_counts.values)):
            ax.text(i, v + 1, str(v), ha='center', fontweight='bold')
        return fig
    
    def plot_chest_pain():
        fig, ax = plt.subplots(figsize=(8, 5))
        cp_counts = df['cp'].value_counts().sort_index()
        cp_labels = ['Typical\nAngina', 'Atypical\nAngina', 'Non-anginal\nPain', 'Asymptomatic']
        colors = ['#ff6b6b', '#ffd93d', '#6bcf7f', '#4ecdc4']
        
        # Ensure we have correct indices
        x_pos = list(cp_counts.index)
        bars = ax.bar(x_pos, cp_counts.values, color=[colors[i] if i < len(colors) else '#cccccc' for i in x_pos], 
                      alpha=0.8, edgecolor='black', linewidth=1.5)
        
        ax.set_xticks(x_pos)
        ax.set_xticklabels([cp_labels[i] if i < len(cp_labels) else f'Type {i}' for i in x_pos], fontsize=9)
        ax.set_ylabel('Count', fontsize=11, fontweight='bold')
        ax.set_title('Chest Pain Type Distribution', fontsize=13, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        for i, (idx, v) in enumerate(zip(x_pos, cp_counts.values)):
            ax.text(idx, v + 1, str(int(v)), ha='center', fontweight='bold', fontsize=10)
        
        return fig
    
    def plot_fbs_exang_risk():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Fasting Blood Sugar vs Risk
        fbs_vals = df['fbs'].unique()
        fbs_low_risk = [(df['fbs'] == val) & (df['output'] == 0) for val in sorted(fbs_vals)]
        fbs_high_risk = [(df['fbs'] == val) & (df['output'] == 1) for val in sorted(fbs_vals)]
        
        fbs_low_counts = [sum(cond) for cond in fbs_low_risk]
        fbs_high_counts = [sum(cond) for cond in fbs_high_risk]
        
        x_fbs = range(len(sorted(fbs_vals)))
        width = 0.35
        ax1.bar([x - width/2 for x in x_fbs], fbs_low_counts, width, label='Low Risk', color='#28a745', alpha=0.8, edgecolor='black', linewidth=1.5)
        ax1.bar([x + width/2 for x in x_fbs], fbs_high_counts, width, label='High Risk', color='#dc3545', alpha=0.8, edgecolor='black', linewidth=1.5)
        
        ax1.set_xlabel('Fasting Blood Sugar\n(0=≤120, 1=>120 mg/dl)', fontsize=10, fontweight='bold')
        ax1.set_ylabel('Count', fontsize=10, fontweight='bold')
        ax1.set_title('Fasting Blood Sugar vs Risk', fontsize=12, fontweight='bold')
        ax1.set_xticks(x_fbs)
        ax1.set_xticklabels(sorted(fbs_vals))
        ax1.legend(loc='upper right')
        ax1.grid(axis='y', alpha=0.3)
        
        # Exercise Angina vs Risk
        exang_vals = sorted(df['exang'].unique())
        exang_low_risk = [(df['exang'] == val) & (df['output'] == 0) for val in exang_vals]
        exang_high_risk = [(df['exang'] == val) & (df['output'] == 1) for val in exang_vals]
        
        exang_low_counts = [sum(cond) for cond in exang_low_risk]
        exang_high_counts = [sum(cond) for cond in exang_high_risk]
        
        x_exang = range(len(exang_vals))
        ax2.bar([x - width/2 for x in x_exang], exang_low_counts, width, label='Low Risk', color='#28a745', alpha=0.8, edgecolor='black', linewidth=1.5)
        ax2.bar([x + width/2 for x in x_exang], exang_high_counts, width, label='High Risk', color='#dc3545', alpha=0.8, edgecolor='black', linewidth=1.5)
        
        ax2.set_xlabel('Exercise-Induced Angina\n(0=No, 1=Yes)', fontsize=10, fontweight='bold')
        ax2.set_ylabel('Count', fontsize=10, fontweight='bold')
        ax2.set_title('Exercise Angina vs Risk', fontsize=12, fontweight='bold')
        ax2.set_xticks(x_exang)
        ax2.set_xticklabels(['No', 'Yes'])
        ax2.legend(loc='upper right')
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        return fig
        
        return fig
    
    def plot_feature_ranges():
        fig, ax = plt.subplots(figsize=(10, 5))
        features_to_plot = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
        feature_labels = ['Age\n(years)', 'Resting BP\n(mmHg)', 'Cholesterol\n(mg/dl)', 'Max HR\n(bpm)', 'Oldpeak\n(ST depression)']
        
        mins = [df[feat].min() for feat in features_to_plot]
        maxs = [df[feat].max() for feat in features_to_plot]
        means = [df[feat].mean() for feat in features_to_plot]
        
        x = range(len(features_to_plot))
        colors = ['#667eea', '#764ba2', '#f093fb', '#4facfe', '#00f2fe']
        
        ax.bar(x, maxs, alpha=0.3, label='Max', color=colors, edgecolor='black', linewidth=1.5)
        ax.scatter(x, means, color=colors, s=100, zorder=5, label='Mean', edgecolor='black', linewidth=1.5)
        
        ax.set_xticks(x)
        ax.set_xticklabels(feature_labels, fontsize=10)
        ax.set_ylabel('Value Range', fontsize=11, fontweight='bold')
        ax.set_title('Key Health Metrics - Range and Mean Values', fontsize=13, fontweight='bold')
        ax.legend(loc='upper left', fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        
        return fig
    
    # Generate all graphs
    dataset_graphs['output'] = generate_graph(plot_output_distribution)
    dataset_graphs['age'] = generate_graph(plot_age_distribution)
    dataset_graphs['vitals'] = generate_graph(plot_cholesterol_bp)
    dataset_graphs['heart_rate'] = generate_graph(plot_heart_rate)
    dataset_graphs['sex'] = generate_graph(plot_sex_distribution)
    dataset_graphs['chest_pain'] = generate_graph(plot_chest_pain)
    dataset_graphs['risk_factors'] = generate_graph(plot_fbs_exang_risk)
    dataset_graphs['feature_ranges'] = generate_graph(plot_feature_ranges)
    
else:
    print(f"⚠️ Dataset file not found at {data_path}")

FEATURE_LABELS = {
    'age': 'Age',
    'sex': 'Sex',
    'cp': 'Chest pain type',
    'trestbps': 'Resting blood pressure',
    'chol': 'Cholesterol',
    'fbs': 'Fasting blood sugar',
    'restecg': 'Resting ECG',
    'thalach': 'Maximum heart rate',
    'exang': 'Exercise-induced angina',
    'oldpeak': 'ST depression (oldpeak)',
    'slope': 'Slope of peak exercise ST segment',
    'ca': 'Colored major vessels',
    'thal': 'Thalassemia'
}

MODEL_FEATURE_ORDER = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
]

RULE_BASED_REASONS = [
    ('chol', lambda value: value > 240, 'High cholesterol'),
    ('thalach', lambda value: value < 100, 'Low maximum heart rate'),
    ('exang', lambda value: value == 1, 'Exercise-induced angina'),
    ('oldpeak', lambda value: value > 2, 'High ST depression'),
    ('trestbps', lambda value: value > 140, 'High resting blood pressure')
]

FEATURE_IMPORTANCE = {}
if model is not None:
    importances = model.get_feature_importance()
    FEATURE_IMPORTANCE = {
        feature_name: float(score)
        for feature_name, score in zip(MODEL_FEATURE_ORDER, importances)
    }


def generate_personalized_recommendations(feature_values, risk_percentage, prediction):
    """Generate personalized health recommendations based on patient values and risk"""
    recommendations = []
    
    # Critical recommendations based on risk level
    if risk_percentage > 70:
        recommendations.append({
            'category': '🚨 Critical Alert',
            'priority': 'high',
            'items': [
                'Seek immediate medical consultation with a cardiologist',
                'Get comprehensive cardiac evaluation including stress test and ECG',
                'Consider advanced screening like coronary angiography if recommended',
                'Monitor blood pressure and heart rate daily'
            ]
        })
    elif risk_percentage > 40:
        recommendations.append({
            'category': '⚠️ Moderate Risk',
            'priority': 'medium',
            'items': [
                'Schedule an appointment with your doctor for detailed assessment',
                'Get baseline cardiac tests (ECG, stress test, blood work)',
                'Consider preventive medications if recommended by doctor',
                'Increase monitoring frequency'
            ]
        })
    else:
        recommendations.append({
            'category': '✅ Low Risk',
            'priority': 'low',
            'items': [
                'Maintain current healthy lifestyle',
                'Continue regular annual health checkups',
                'Stay active and maintain healthy diet',
                'Monitor risk factors periodically'
            ]
        })
    
    # Specific recommendations based on patient values
    specific_recs = []
    
    # Cholesterol management
    chol = feature_values.get('chol', 0)
    if chol > 240:
        specific_recs.append({
            'factor': 'High Cholesterol',
            'icon': '🩸',
            'recommendations': [
                'Reduce saturated fat and cholesterol intake',
                'Increase fiber intake (oats, beans, vegetables)',
                'Consider statin therapy if recommended by doctor',
                'Check lipid panel every 3-6 months'
            ]
        })
    elif chol > 200:
        specific_recs.append({
            'factor': 'Elevated Cholesterol',
            'icon': '🩸',
            'recommendations': [
                'Moderate dietary changes to reduce cholesterol',
                'Increase physical activity to 150 mins/week',
                'Monitor through regular blood tests'
            ]
        })
    
    # Blood pressure management
    trestbps = feature_values.get('trestbps', 0)
    if trestbps > 140:
        specific_recs.append({
            'factor': 'High Blood Pressure',
            'icon': '📊',
            'recommendations': [
                'Reduce sodium intake to less than 2,300mg daily',
                'Limit alcohol consumption',
                'Practice stress management techniques',
                'Consider blood pressure medication if recommended'
            ]
        })
    elif trestbps > 130:
        specific_recs.append({
            'factor': 'Elevated Blood Pressure',
            'icon': '📊',
            'recommendations': [
                'Make lifestyle modifications to lower BP',
                'Increase aerobic exercise gradually',
                'Monitor blood pressure regularly at home'
            ]
        })
    
    # Heart rate concerns
    thalach = feature_values.get('thalach', 0)
    if thalach < 60:
        specific_recs.append({
            'factor': 'Low Resting Heart Rate',
            'icon': '💓',
            'recommendations': [
                'Have arrhythmia evaluated by cardiologist',
                'Avoid sudden strenuous activities',
                'Monitor for symptoms like dizziness or fatigue'
            ]
        })
    
    # Exercise-induced angina
    exang = feature_values.get('exang', 0)
    if exang == 1:
        specific_recs.append({
            'factor': 'Exercise-Induced Angina',
            'icon': '⚡',
            'recommendations': [
                'Consult doctor before intense exercise',
                'Warm up gradually before physical activity',
                'Keep prescribed medications available during exercise',
                'Stop exercise if chest pain occurs and seek medical help'
            ]
        })
    
    # ST depression (oldpeak)
    oldpeak = feature_values.get('oldpeak', 0)
    if oldpeak > 2:
        specific_recs.append({
            'factor': 'Significant ST Depression',
            'icon': '📈',
            'recommendations': [
                'Get stress test evaluation if not done recently',
                'Consider cardiac imaging studies',
                'May need advanced treatment based on cardiologist assessment',
                'Regular cardiac monitoring recommended'
            ]
        })
    
    # Add general lifestyle recommendations if not already covered
    if not any(r['factor'] == 'Lifestyle' for r in specific_recs):
        specific_recs.append({
            'factor': 'Lifestyle Optimization',
            'icon': '🏥',
            'recommendations': [
                'Exercise 150 minutes per week (moderate intensity)',
                'Eat heart-healthy Mediterranean diet',
                'Maintain healthy BMI (18.5-24.9)',
                'Sleep 7-9 hours per night'
            ]
        })
    
    return {
        'general': recommendations,
        'specific': specific_recs
    }


def build_prediction_reasons(feature_values, top_n=3):
    """Return a short list of user-specific reasons for the prediction."""
    reasons = []
    seen = set()

    # Rule-based reasons take priority because they are easy to understand.
    for feature_name, condition, label in RULE_BASED_REASONS:
        value = feature_values.get(feature_name)
        if value is not None and condition(value):
            reasons.append(label)
            seen.add(label)
        if len(reasons) >= top_n:
            return reasons[:top_n]

    # Fall back to the most important features from CatBoost.
    if model is not None and len(reasons) < top_n:
        ranked_features = sorted(
            FEATURE_IMPORTANCE.items(),
            key=lambda item: item[1],
            reverse=True
        )

        for feature_name, _ in ranked_features:
            if len(reasons) >= top_n:
                break

            label = FEATURE_LABELS.get(feature_name, feature_name.replace('_', ' ').title())
            value = feature_values.get(feature_name)

            if feature_name == 'chol' and value is not None and value > 200:
                reason = 'Cholesterol is contributing to risk'
            elif feature_name == 'trestbps' and value is not None and value > 120:
                reason = 'Resting blood pressure is elevated'
            elif feature_name == 'thalach' and value is not None and value < 120:
                reason = 'Maximum heart rate is lower than expected'
            elif feature_name == 'oldpeak' and value is not None and value > 1:
                reason = 'ST depression is contributing to risk'
            else:
                reason = f'{label} is influencing the prediction'

            if reason not in seen:
                reasons.append(reason)
                seen.add(reason)

    return reasons[:top_n]

@app.route('/')
def home():
    print("Rendering index.html from:", os.path.abspath("templates/index.html"))
    return render_template('index.html', dataset_stats=dataset_stats, dataset_graphs=dataset_graphs)

@app.route('/predict', methods=['POST'])
def predict():
    # Check if the model is loaded
    if model is None:
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return jsonify({'error': 'Model not loaded. Check server logs.'}), 400
        return render_template('index.html', prediction_text="Error: Model not loaded. Check server logs.", result_class="error", dataset_stats=dataset_stats)

    try:
        # Get values from the form
        age = float(request.form['age'])
        sex = float(request.form['sex'])
        cp = float(request.form['cp'])
        trestbps = float(request.form['trestbps'])
        chol = float(request.form['chol'])
        fbs = float(request.form['fbs'])
        restecg = float(request.form['restecg'])
        thalach = float(request.form['thalach'])
        exang = float(request.form['exang'])
        oldpeak = float(request.form['oldpeak'])
        slope = float(request.form['slope'])
        ca = float(request.form['ca'])
        thal = float(request.form['thal'])

        feature_values = {
            'age': age,
            'sex': sex,
            'cp': cp,
            'trestbps': trestbps,
            'chol': chol,
            'fbs': fbs,
            'restecg': restecg,
            'thalach': thalach,
            'exang': exang,
            'oldpeak': oldpeak,
            'slope': slope,
            'ca': ca,
            'thal': thal
        }

        # Create an array for prediction
        input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                                thalach, exang, oldpeak, slope, ca, thal]])
        prediction = model.predict(input_data)[0]
        
        # Get prediction probability
        try:
            prediction_proba = model.predict_proba(input_data)[0]
            risk_probability = float(prediction_proba[1]) * 100 if len(prediction_proba) > 1 else 0
        except:
            risk_probability = 100 if prediction == 1 else 0

        if prediction == 1:
            result = "⚠️ High risk of Heart Attack! Consult a doctor immediately."
            result_class = "high-risk"
        else:
            result = "✅ Low risk. Keep maintaining a healthy lifestyle!"
            result_class = "low-risk"

        reasons = build_prediction_reasons(feature_values)
        
        # Generate personalized recommendations
        personalized_recs = generate_personalized_recommendations(feature_values, risk_probability, prediction)

        # Create chart data
        chart_data = {
            'risk_probability': round(risk_probability, 2),
            'safe_probability': round(100 - risk_probability, 2),
            'features': {
                'Age': age,
                'Sex': 'Male' if sex == 1 else 'Female',
                'Chest Pain': int(cp),
                'Resting BP': trestbps,
                'Cholesterol': chol,
                'Fasting BS': int(fbs),
                'Resting ECG': int(restecg),
                'Max HR': thalach,
                'Exercise Angina': int(exang),
                'Oldpeak': oldpeak,
                'Slope': int(slope),
                'Colored Vessels': int(ca),
                'Thalassemia': int(thal)
            },
            'feature_values': [age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal],
            'prediction': int(prediction)
        }

        response_data = {
            'risk': round(risk_probability, 2),
            'reasons': reasons,
            'prediction_text': result,
            'result_class': result_class,
            'chart_data': chart_data,
            'personalized_recs': personalized_recs
        }

        if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return jsonify(response_data)

        return render_template('index.html', 
                             prediction_text=result, 
                             result_class=result_class, 
                             dataset_stats=dataset_stats,
                             dataset_graphs=dataset_graphs,
                             chart_data=json.dumps(chart_data),
                             reasons=reasons,
                             personalized_recs=personalized_recs,
                             risk_probability=round(risk_probability, 2))

    except Exception as e:
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return jsonify({'error': str(e)}), 400

        return render_template('index.html', 
                             prediction_text=f"Error: {e}", 
                             result_class="error", 
                             dataset_stats=dataset_stats,
                             dataset_graphs=dataset_graphs,
                             chart_data=None,
                             reasons=[],
                             personalized_recs=None)

if __name__ == '__main__':
    app.run(debug=True)
