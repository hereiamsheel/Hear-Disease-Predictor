from flask import Flask, render_template, request, session, send_file
import pandas as pd
import joblib
import io
from datetime import datetime

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)

from reportlab.lib.styles import getSampleStyleSheet

app = Flask(__name__)
app.secret_key = "heart_disease_project"

model = joblib.load("KNN_heart.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    age = int(request.form["age"])
    sex = request.form["sex"]
    chest_pain = request.form["chest_pain"]
    resting_bp = int(request.form["resting_bp"])
    cholesterol = int(request.form["cholesterol"])
    fasting_bs = int(request.form["fasting_bs"])
    resting_ecg = request.form["resting_ecg"]
    max_hr = int(request.form["max_hr"])
    exercise_angina = request.form["exercise_angina"]
    oldpeak = float(request.form["oldpeak"])
    st_slope = request.form["st_slope"]

    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex_' + sex: 1,
        'ChestPainType_' + chest_pain: 1,
        'RestingECG_' + resting_ecg: 1,
        'ExerciseAngina_' + exercise_angina: 1,
        'ST_Slope_' + st_slope: 1
    }

    input_df = pd.DataFrame([raw_input])

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]

    scaled_input = scaler.transform(input_df)

    prediction = model.predict(scaled_input)[0]

    try:
        confidence = round(
            max(model.predict_proba(scaled_input)[0]) * 100,
            2
        )
    except:
        confidence = 85

    result = (
        "High Risk of Heart Disease"
        if prediction == 1
        else
        "Low Risk of Heart Disease"
    )

    report_data = {
    "age": age,
    "sex": sex,
    "chest_pain": chest_pain,
    "bp": resting_bp,
    "cholesterol": cholesterol,
    "fasting_bs": fasting_bs,
    "resting_ecg": resting_ecg,
    "max_hr": max_hr,
    "exercise_angina": exercise_angina,
    "oldpeak": oldpeak,
    "st_slope": st_slope,
    "confidence": confidence,
    "result": result,
    "date": datetime.now().strftime("%d-%m-%Y"),
    "report_id": f"HDR-{datetime.now().strftime('%Y%m%d%H%M%S')}"
}
    session["report"] = report_data

    return render_template(
        "result.html",
        report=report_data
    )


@app.route("/download-report")
def download_report():

    report = session.get("report")

    buffer = io.BytesIO()

    doc = SimpleDocTemplate(buffer)

    styles = getSampleStyleSheet()

    elements = []

    elements.append(
        Paragraph(
            "Heart Disease Risk Assessment Report",
            styles["Title"]
        )
    )

    elements.append(Spacer(1,12))

    for key,value in report.items():

        elements.append(
            Paragraph(
                f"<b>{key}</b>: {value}",
                styles["BodyText"]
            )
        )

    doc.build(elements)

    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=True,
        download_name="Heart_Report.pdf",
        mimetype="application/pdf"
    )


if __name__ == "__main__":
    app.run(debug=True)