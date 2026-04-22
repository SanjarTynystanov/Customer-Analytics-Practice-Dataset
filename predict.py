import joblib
import pandas as pd


# Load models
kmeans = joblib.load('models/kmeans_model.pkl')
scaler = joblib.load('models/scaler.pkl')
le = joblib.load('models/label_encoder.pkl')


def predict_cluster(gender, age, annual_income, spending_score,
                    estimated_savings, credit_score, loyalty_years):

    # Validate gender
    gender = gender.capitalize()
    if gender not in le.classes_:
        raise ValueError(f"Gender must be one of {list(le.classes_)}")

    # Prepare input data
    input_data = pd.DataFrame({
        'Age': [age],
        'Annual Income (k$)': [annual_income],
        'Spending Score (1-100)': [spending_score],
        'Estimated Savings (k$)': [estimated_savings],
        'Credit Score': [credit_score],
        'Loyalty Years': [loyalty_years],
        'Gender_Encoded': [le.transform([gender])[0]]
    })

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Predict cluster
    cluster = int(kmeans.predict(input_scaled)[0])

    # Cluster interpretation
    cluster_labels = {
        0: "💰 Budget Conscious - Low spender, moderate income",
        1: "⭐ Premium Customer - High spender, high income",
        2: "📈 Growing Spender - Medium income, increasing spending",
        3: "🛍️ Occasional Shopper - Moderate spending, regular purchases",
        4: "💎 Luxury Enthusiast - High income, selective spending"
    }

    return cluster, cluster_labels.get(cluster, "Unknown Segment")


if __name__ == "__main__":
    print("=" * 50)
    print("CUSTOMER SEGMENTATION PREDICTOR")
    print("=" * 50)
    print("\nEnter customer details to predict their segment:")

    try:
        # 👇 Переименованные переменные (нет warning)
        user_gender = input("Gender (Male/Female): ").strip()
        user_age = float(input("Age: "))
        user_income = float(input("Annual Income (k$): "))
        user_spending = float(input("Spending Score (1-100): "))
        user_savings = float(input("Estimated Savings (k$): "))
        user_credit = float(input("Credit Score: "))
        user_loyalty = float(input("Loyalty Years: "))

        cluster, label = predict_cluster(
            user_gender,
            user_age,
            user_income,
            user_spending,
            user_savings,
            user_credit,
            user_loyalty
        )

        print("\n" + "=" * 50)
        print("PREDICTION RESULT")
        print("=" * 50)
        print(f"🆔 Customer Cluster: {cluster}")
        print(f"📊 Segment Type: {label}")
        print("=" * 50)

    except ValueError as ve:
        print(f"\n❌ Input Error: {ve}")
    except Exception as e:
        print(f"\n❌ Unexpected Error: {e}")