# src/ai_recommendation.py
import os
import pandas as pd
from utils import load_data, WEB_DIR, render_html
from dotenv import load_dotenv
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

USE_OPENAI = OPENAI_API_KEY is not None
if USE_OPENAI:
    import openai
    openai.api_key = OPENAI_API_KEY

def generate_with_llm(predicted_result, age, medical_condition, medication):
    prompt = f"""
You are a compassionate experienced physician creating a concise recommendation.
Patient attributes:
- Age: {age}
- Medical Condition: {medical_condition}
- Medication: {medication}
Predicted test result: {predicted_result}

Produce a short (3-6 sentences) doctor-style recommendation focusing on:
1) Suggested immediate actions or next tests.
2) Lifestyle or medication notes.
3) A friendly sign-off sentence.

Keep language clear and avoid medical jargon the patient won't understand.
"""
    if USE_OPENAI:
        try:
            resp = openai.Completion.create(
                engine="text-davinci-003",
                prompt=prompt,
                max_tokens=160,
                temperature=0.6,
                n=1
            )
            text = resp.choices[0].text.strip()
            return text
        except Exception as e:
            print("OpenAI request failed:", e)
    # Fallback
    lines = []
    lines.append(f"As a clinician I note the predicted test result: {predicted_result}.")
    lines.append(f"Given the patient's age ({age}) and medical condition ({medical_condition}), I recommend confirming with a targeted test or follow-up appointment.")
    lines.append(f"Review current medication: {medication}. Consider medication review for interactions or dose adjustments.")
    lines.append("Maintain hydration and rest. If symptoms worsen, seek immediate care.")
    lines.append("Follow up with your primary physician within 3–7 days for review.")
    return " ".join(lines)

def sample_run():
    df = load_data()
    sample = df.dropna(subset=["Age"]).iloc[0] if len(df) > 0 else None
    if sample is not None:
        age = sample.get("Age", "Unknown")
        med_cond = sample.get("Medical Condition", "Unknown")
        medication = sample.get("Medication", "Unknown")
        pred = sample.get("Test Results", "Abnormal")
    else:
        age, med_cond, medication, pred = "45", "Hypertension", "Lisinopril", "Abnormal"

    rec = generate_with_llm(pred, age, med_cond, medication)

    body = f"""
    <section class="card">
      <h2>Input (sample)</h2>
      <ul>
        <li><strong>Age</strong>: {age}</li>
        <li><strong>Medical Condition</strong>: {med_cond}</li>
        <li><strong>Medication</strong>: {medication}</li>
        <li><strong>Predicted Test Result</strong>: {pred}</li>
      </ul>
    </section>

    <section class="card">
      <h2>AI Doctor Recommendation</h2>
      <div class="recommendation">{rec}</div>
    </section>
    """
    out_html = WEB_DIR / "task4_ai_recommendation.html"
    render_html(out_html, "Task 4 — AI Doctor Recommendation", body)
    print("Saved AI recommendation page:", out_html)

if __name__ == "__main__":
    sample_run()
