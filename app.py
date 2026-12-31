import os
import re
import sqlite3
import joblib
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

MODEL_PATH = os.path.join("models", "scam_text_model.pkl")
DATA_PATH = os.path.join("data", "spam.csv")
DB_PATH = "scam_shield.db"

st.set_page_config(page_title="Scam Shield AI", page_icon="🛡️", layout="centered")
st.title("🛡️ Scam Shield AI")
st.caption("Hybrid ML message risk check + SQLite phone report lookup")


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS phone_reports (
            phone TEXT PRIMARY KEY,
            report_count INTEGER DEFAULT 0,
            scam_type TEXT DEFAULT 'User Reported'
        )
    """)
    demo_rows = [
        ("+919000000001", 45, "Fake KYC / Bank"),
        ("+919000000002", 3, "Promotional Spam"),
    ]
    cur.executemany(
        "INSERT OR IGNORE INTO phone_reports (phone, report_count, scam_type) VALUES (?, ?, ?)",
        demo_rows,
    )
    conn.commit()
    conn.close()


def normalize_phone(raw: str) -> str:
    digits = re.sub(r"[^\d+]", "", raw.strip())
    if digits and not digits.startswith("+"):
        digits = "+91" + digits[-10:]
    return digits


def rule_risk_score(text: str) -> tuple[float, list[str]]:
    lower = text.lower()
    reasons = []
    score = 0.0

    keywords = ["otp", "kyc", "urgent", "blocked", "verify", "lottery", "prize", "click", "refund", "amount", "bank"]
    hits = [k for k in keywords if k in lower]
    if hits:
        score += min(0.5, 0.15 * len(hits))
        reasons.append(f"Suspicious words: {', '.join(hits)}")

    if re.search(r"(https?://|bit\.ly|tinyurl|t\.co|goo\.gl)", lower):
        score += 0.35
        reasons.append("Contains link / shortened URL")

    if "http://" in lower:
        score += 0.15
        reasons.append("Unencrypted http:// link")

    return min(score, 1.0), reasons


@st.cache_resource
def load_or_train_model():
    # 1. If pre-trained model exists, load it
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)

    # 2. If data/spam.csv exists, train automatically
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH, encoding="latin-1")[["v1", "v2"]].dropna()
        df.columns = ["label", "text"]
        df["target"] = df["label"].map({"ham": 0, "spam": 1})
    else:
        # 3. Built-in fallback sample data so the app ALWAYS works immediately
        samples = [
            ("Congratulations! You won a free prize. Click here to claim urgent", 1),
            ("Your bank account is blocked. Share OTP to update KYC immediately", 1),
            ("Win lottery cash reward now call this number", 1),
            ("URGENT refund pending verify your UPI link http://bit.ly/fake", 1),
            ("Free gift voucher click the link now", 1),
            ("Hey are we meeting for lunch today?", 0),
            ("Can you send me the project notes before 5pm?", 0),
            ("I will call you back in 10 minutes", 0),
            ("Hi mom reached home safely", 0),
            ("Okay sounds good see you tomorrow", 0),
        ]
        df = pd.DataFrame(samples, columns=["text", "target"])

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    pipeline.fit(df["text"], df["target"])

    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    return pipeline


init_db()
model = load_or_train_model()

tab1, tab2 = st.tabs(["📩 Check Message", "📞 Check Phone Number"])

with tab1:
    msg = st.text_area("Paste SMS / WhatsApp / Email text", height=130)
    if st.button("Analyze Message", type="primary"):
        if not msg.strip():
            st.warning("Konjam text paste pannunga.")
        else:
            ml_prob = float(model.predict_proba([msg])[0][1])
            rule_prob, reasons = rule_risk_score(msg)
            hybrid_score = (0.7 * ml_prob) + (0.3 * rule_prob)
            pct = round(hybrid_score * 100, 1)

            st.metric("Hybrid Scam Risk", f"{pct}%")
            if pct >= 70:
                st.error("High Scam Risk — link click pannatha / OTP share pannatha.")
            elif pct >= 40:
                st.warning("Suspicious — sender-a verify pannunga.")
            else:
                st.success("Looks Safe (Low Risk)")

            if reasons:
                st.write("**Signals:**", ", ".join(reasons))

with tab2:
    raw_phone = st.text_input("Enter phone number (demo/test format like +919000000001)")
    scam_type = st.selectbox("Report category (if reporting)", ["Fake KYC / Bank", "UPI Fraud", "Job Scam", "Spam"])

    col1, col2 = st.columns(2)
    phone = normalize_phone(raw_phone)

    if col1.button("Lookup Number", type="primary") and phone:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT report_count, scam_type FROM phone_reports WHERE phone = ?", (phone,))
        row = cur.fetchone()
        conn.close()

        if row is None:
            st.info(f"`{phone}` — No scam reports in local DB (new/unknown number; stay cautious).")
        else:
            count, category = row
            if count >= 20:
                st.error(f"`{phone}` — High Risk ({count} reports, {category})")
            else:
                st.warning(f"`{phone}` — Caution ({count} reports, {category})")

    if col2.button("Report as Scam") and phone:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO phone_reports (phone, report_count, scam_type)
            VALUES (?, 1, ?)
            ON CONFLICT(phone) DO UPDATE SET
                report_count = report_count + 1,
                scam_type = excluded.scam_type
        """, (phone, scam_type))
        conn.commit()
        conn.close()
        st.success(f"`{phone}` report count updated in SQLite!")
