# src/ai_api.py
"""
Flask API for Task 4 — AI Doctor Recommendation Generator.

POST /generate
  Request JSON:
    { "age": "...", "medical_condition": "...", "medication": "...", "predicted_result": "..." }

  Response JSON:
    { "recommendation": "...", "source": "openai" | "fallback", "warning": optional }

Notes:
- If OPENAI_API_KEY is set in environment/.env, this will call OpenAI (text-davinci-003).
- If not present or call fails, returns a safe fallback templated recommendation.
- Run locally only (do NOT expose without auth).
"""
from flask import Flask, request, jsonify
from dotenv import load_dotenv
import os

load_dotenv()  # loads .env if present

app = Flask(__name__)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
USE_OPENAI = bool(OPENAI_API_KEY)

if USE_OPENAI:
    try:
        import openai
        openai.api_key = OPENAI_API_KEY
    except Exception as e:
        USE_OPENAI = False
        print("OpenAI SDK not available or failed to import:", e)

def fallback_recommendation(predicted_result, age, medical_condition, medication):
    # Safe templated recommendation (non-diagnostic)
    lines = []
    lines.append(f"As a clinician I note the predicted test result: {predicted_result}.")
    if age:
        lines.append(f"Given the patient's age ({age}) and condition ({medical_condition}), consider confirming this result with a targeted follow-up test (e.g., repeat the test or additional labs/imaging as appropriate).")
    else:
        lines.append(f"Given the condition ({medical_condition}), consider confirming this result with a targeted follow-up test.")
    if medication and medication.lower() not in ['unknown','none','n/a','']:
        lines.append(f"Please review current medication ({medication}) for interactions or dose adjustments.")
    lines.append("Maintain hydration, rest, and avoid strenuous activity until follow-up. If symptoms worsen (fever, severe pain, shortness of breath), seek immediate care.")
    lines.append("Follow up with your primary care physician within 3–7 days for review.")
    return " ".join(lines)

@app.route("/generate", methods=["POST"])
def generate():
    try:
        data = request.get_json(force=True)
    except Exception as e:
        return jsonify({"error":"Invalid JSON payload", "details": str(e)}), 400

    age = data.get("age", "Unknown")
    medical_condition = data.get("medical_condition", "Unknown")
    medication = data.get("medication", "Unknown")
    predicted_result = data.get("predicted_result", "Abnormal")

    # If OpenAI available, call it
    if USE_OPENAI:
        prompt = (
            f"You are a compassionate and concise physician writing a short recommendation.\n\n"
            f"Patient details:\n- Age: {age}\n- Medical condition: {medical_condition}\n- Medication: {medication}\n- Predicted test result: {predicted_result}\n\n"
            "Write 3–6 short sentences focusing on:\n"
            "1) immediate next steps or tests;\n"
            "2) medication or lifestyle notes;\n"
            "3) a friendly sign-off.\n"
            "Use clear, non-alarming language suitable for a patient. Avoid technical jargon."
        )
        try:
            resp = openai.Completion.create(
                engine="text-davinci-003",
                prompt=prompt,
                max_tokens=160,
                temperature=0.6,
                n=1
            )
            text = resp.choices[0].text.strip()
            return jsonify({"recommendation": text, "source": "openai"}), 200
        except Exception as e:
            # if OpenAI fails, return fallback with warning
            fallback = fallback_recommendation(predicted_result, age, medical_condition, medication)
            return jsonify({"recommendation": fallback, "source": "fallback", "warning": str(e)}), 200

    # No OpenAI key — return fallback
    fallback = fallback_recommendation(predicted_result, age, medical_condition, medication)
    return jsonify({"recommendation": fallback, "source": "fallback"}), 200

if __name__ == "__main__":
    # Run locally
    app.run(host="127.0.0.1", port=7860, debug=False)
