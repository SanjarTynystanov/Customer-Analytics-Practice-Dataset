from flask import Flask, render_template, request, jsonify, send_file
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load models
kmeans = joblib.load('models/kmeans_model.pkl')
scaler = joblib.load('models/scaler.pkl')
le = joblib.load('models/label_encoder.pkl')

# Load sample data
sample_df = pd.read_csv('models/sample_data.csv')

# Cluster labels
CLUSTER_LABELS = {
    0: "Budget Conscious - Low spender, moderate income",
    1: "Premium Customer - High spender, high income",
    2: "Growing Spender - Medium income, increasing spending",
    3: "Occasional Shopper - Moderate spending, regular purchases",
    4: "Luxury Enthusiast - High income, selective spending"
}


def get_cluster_color(cluster):
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
    return colors[cluster % len(colors)]


@app.route('/')
def home():
    sample_html = sample_df[['CustomerID', 'Gender', 'Age', 'Annual Income (k$)',
                             'Spending Score (1-100)', 'Preferred Category']].head(10).to_html(
        classes='table table-striped', index=False)

    return render_template('index.html',
                           sample_data=sample_html,
                           cluster_labels=CLUSTER_LABELS)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        gender = request.form['gender']
        age = float(request.form['age'])
        annual_income = float(request.form['annual_income'])
        spending_score = float(request.form['spending_score'])
        estimated_savings = float(request.form['estimated_savings'])
        credit_score = float(request.form['credit_score'])
        loyalty_years = float(request.form['loyalty_years'])

        # Prepare input
        input_data = pd.DataFrame({
            'Age': [age],
            'Annual Income (k$)': [annual_income],
            'Spending Score (1-100)': [spending_score],
            'Estimated Savings (k$)': [estimated_savings],
            'Credit Score': [credit_score],
            'Loyalty Years': [loyalty_years],
            'Gender_Encoded': [le.transform([gender])[0]]
        })

        # Scale
        input_scaled = scaler.transform(input_data)

        # Predict
        cluster = kmeans.predict(input_scaled)[0]

        # Calculate distances
        distances = []
        for center in kmeans.cluster_centers_:
            dist = np.linalg.norm(input_scaled - center.reshape(1, -1))
            distances.append(float(dist))

        return jsonify({
            'success': True,
            'cluster': int(cluster),
            'label': CLUSTER_LABELS.get(cluster, "Unknown Segment"),
            'color': get_cluster_color(cluster),
            'distances': distances
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/cluster_visualization.png')
def serve_cluster_viz():
    return send_file('cluster_visualization.png', mimetype='image/png')


if __name__ == '__main__':
    app.run(debug=True, port=5000)