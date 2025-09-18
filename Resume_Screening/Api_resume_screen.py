from flask import Flask, request, jsonify
import pickle
from tensorflow.keras.models import load_model


# Load saved model & vectorizer
model = load_model("C:\\Users\\Ilyass Boudrous\\Downloads\\resume_screen_model.h5")
with open("C:\\Users\\Ilyass Boudrous\\Downloads\\tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

app = Flask(__name__)

@app.route("/api/resume_screen/predict", methods=["POST"])
def predict():
    data = request.get_json()


    resume_text = data.get("resume", "")
    jd_text = data.get("jobdesc", "")
    combined_text = resume_text + " " + jd_text

    # Transform input
    vector = vectorizer.transform([combined_text]).toarray()

    # Predict
    prob = model.predict(vector)[0][0]
    decision = int(prob >= 0.5)

    return jsonify({
        "probability": float(prob),
        "decision": decision,
        "message": "We should interview this candidate" if decision == 1 else "We should not interview this candidate"
    })

if __name__ == "__main__":
    app.run(debug=True)