# src/ai_recommendation_full.py
"""
Task 4 — AI Doctor Recommendation
- If OPENAI_API_KEY present in environment/.env, will call OpenAI to generate a short recommendation.
- Otherwise falls back to a safe templated recommendation.
- Produces web/task4_ai_recommendation.html with a sample output using a sample patient.
"""
import os
from utils import load_data, render_html, WEB_DIR
from dotenv import load_dotenv
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
USE_OPENAI = OPENAI_API_KEY is not None
if USE_OPENAI:
    import openai
    openai.api_key = OPENAI_API_KEY

def generate_recommendation(pred_result, age, medical_condition, medication):
    prompt = f"""
You are a compassionate physician writing a short recommendation for a patient.
Age: {age}
Medical condition: {medical_condition}
Medication: {medication}
Predicted test result: {pred_result}

Write 3-6 short sentences:
- immediate next steps or tests
- medication or lifestyle notes
- clear, non-alarming sign-off
"""
    if USE_OPENAI:
        try:
            resp = openai.Completion.create(model="text-davinci-003", prompt=prompt, max_tokens=160, temperature=0.6)
            text = resp.choices[0].text.strip()
            return text
        except Exception as e:
            print("OpenAI call failed:", e)
    # fallback
    lines = []
    lines.append(f"As a clinician, I note the predicted test result: {pred_result}.")
    lines.append(f"Given the patient's age ({age}) and condition ({medical_condition}), I recommend confirming with a targeted follow-up test.")
    lines.append(f"Review current medication ({medication}) for interactions; consider medication review if symptoms persist.")
    lines.append("Stay hydrated, rest, and avoid strenuous activity. If symptoms worsen (fever, severe pain, shortness of breath), seek immediate care.")
    lines.append("Please follow up with your primary physician within 3–7 days.")
    return " ".join(lines)

def run_and_write():
    df = load_data()
    # pick a sample patient (first with non-null Age)
    sample = df.dropna(subset=["Age"]).iloc[0] if len(df) > 0 else None
    if sample is not None:
        age = sample.get("Age", "Unknown")
        cond = sample.get("Medical Condition", "Unknown")
        med = sample.get("Medication", "Unknown")
        # if you have model predictions saved, you could load them; use Test Results as surrogate
        pred = sample.get("Test Results", "Abnormal")
    else:
        age, cond, med, pred = "45", "Hypertension", "Lisinopril", "Abnormal"

    rec = generate_recommendation(pred, age, cond, med)

    body = f"""
    <section class='card'>
      <h2>Sample Input</h2>
      <ul>
        <li><strong>Age</strong>: {age}</li>
        <li><strong>Medical Condition</strong>: {cond}</li>
        <li><strong>Medication</strong>: {med}</li>
        <li><strong>Predicted Test Result</strong>: {pred}</li>
      </ul>
    </section>
    <section class='card'>
      <h2>AI Doctor Recommendation</h2>
      <div class='recommendation'>{rec}</div>
    </section>
    """
    out_html = WEB_DIR / "task4_ai_recommendation.html"
    render_html(out_html, "Task 4 — AI Doctor Recommendation", body)
    print("AI recommendation saved to:", out_html)
    print("\nSample recommendation:\n")
    print(rec)

if __name__ == "__main__":
    run_and_write()
