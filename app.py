import os
import re
import sqlite3
from datetime import datetime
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
st.caption("Hybrid ML + Deep URL & Thanglish Scam Check + Live Analytics Dashboard")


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
    cur.execute("""
        CREATE TABLE IF NOT EXISTS check_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            message_preview TEXT,
            risk_score REAL,
            risk_level TEXT,
            signals TEXT
        )
    """)
    demo_rows = [
        ("+919000000001", 45, "Fake KYC / Bank"),
        ("+919000000002", 18, "UPI Fraud"),
        ("+919000000003", 5, "Promotional Spam"),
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


def deep_url_and_rule_score(text: str) -> tuple[float, list[str]]:
    lower = text.lower()
    reasons = []
    score = 0.0

    keywords = [
        "otp", "kyc", "urgent", "blocked", "verify", "lottery", "prize",
        "click", "refund", "amount", "bank", "upi", "pin", "claim", "winner",
        "pan", "suspend", "free", "podunga", "varum", "aagidum", "anupunga",
    ]
    hits = [k for k in keywords if k in lower]
    if hits:
        score += min(0.5, 0.12 * len(hits))
        reasons.append(f"Suspicious words: {', '.join(hits)}")

    urls = re.findall(r"(https?://\S+|bit\.ly/\S+|tinyurl\.com/\S+|t\.co/\S+|goo\.gl/\S+)", lower)
    if urls:
        score += 0.25
        reasons.append("Contains external link")
        for u in urls:
            if u.startswith("http://"):
                score += 0.15
                reasons.append("Unencrypted http:// link")
            if any(s in u for s in ["bit.ly", "tinyurl", "t.co", "goo.gl"]):
                score += 0.20
                reasons.append("Shortened URL (hides real destination)")
            if "@" in u:
                score += 0.20
                reasons.append("Suspicious '@' symbol inside URL")
            if re.search(r"https?://\d+\.\d+\.\d+\.\d+", u):
                score += 0.25
                reasons.append("Raw IP address used in URL")
            if len(u) > 60:
                score += 0.10
                reasons.append("Unusually long URL")

    return min(score, 1.0), list(dict.fromkeys(reasons))


def log_check(message: str, risk_score: float, risk_level: str, signals: list[str]):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    preview = (message[:60] + "...") if len(message) > 60 else message
    cur.execute(
        "INSERT INTO check_history (timestamp, message_preview, risk_score, risk_level, signals) VALUES (?, ?, ?, ?, ?)",
        (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            preview,
            round(risk_score, 1),
            risk_level,
            ", ".join(signals) if signals else "None",
        ),
    )
    conn.commit()
    conn.close()


@st.cache_resource
def load_or_train_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)

    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH, encoding="latin-1")[["v1", "v2"]].dropna()
        df.columns = ["label", "text"]
        df["target"] = df["label"].map({"ham": 0, "spam": 1})
    else:
        samples = [
            ("Congratulations! You won a free prize. Click here to claim urgent", 1),
            ("Your bank account is blocked. Share OTP to update KYC immediately", 1),
            ("Win lottery cash reward now call this number", 1),
            ("URGENT refund pending verify your UPI link http://bit.ly/fake", 1),
            ("Free gift voucher click the link now", 1),
            ("UPI pin podunga refund varum urgent", 1),
            ("Unga bank KYC block aagidum link click panni verify pannunga", 1),
            ("Part time job earn 5000 daily send message on WhatsApp", 1),
            ("Hey are we meeting for lunch today?", 0),
            ("Can you send me the project notes before 5pm?", 0),
            ("I will call you back in 10 minutes", 0),
            ("Hi mom reached home safely", 0),
            ("Okay sounds good see you tomorrow", 0),
            ("Dinner plan cancel aagiducha? Call pannu", 0),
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

tab1, tab2, tab3 = st.tabs(["📩 Check Message", "📞 Check Phone Number", "📊 Analytics Dashboard"])

with tab1:
    st.subheader("Message & URL Risk Analyzer")
    msg = st.text_area("Paste SMS / WhatsApp / Email / Thanglish message", height=130)
    if st.button("Analyze Message", type="primary"):
        if not msg.strip():
            st.warning("Konjam text paste pannunga.")
        else:
            ml_prob = float(model.predict_proba([msg])[0][1])
            rule_prob, reasons = deep_url_and_rule_score(msg)
            hybrid_score = (0.6 * ml_prob) + (0.4 * rule_prob)
            pct = round(hybrid_score * 100, 1)

            if pct >= 70:
                level = "High Risk"
                st.metric("Hybrid Scam Risk", f"{pct}%")
                st.error("High Scam Risk — link click pannatha / OTP or UPI PIN share pannatha.")
            elif pct >= 40:
                level = "Suspicious"
                st.metric("Hybrid Scam Risk", f"{pct}%")
                st.warning("Suspicious — sender-a verify pannunga.")
            else:
                level = "Safe"
                st.metric("Hybrid Scam Risk", f"{pct}%")
                st.success("Looks Safe (Low Risk)")

            if reasons:
                st.write("**Detected Signals:**", ", ".join(reasons))

            log_check(msg, pct, level, reasons)

with tab2:
    st.subheader("Phone Number Reputation Lookup")
    raw_phone = st.text_input("Enter phone number (demo format: +919000000001)")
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
            st.info(f"`{phone}` — No scam reports in DB (new/unknown number; stay cautious).")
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
                report_count = phone_reports.report_count + 1,
                scam_type = excluded.scam_type
        """, (phone, scam_type))
        conn.commit()
        conn.close()
        st.success(f"`{phone}` report count updated!")

with tab3:
    st.subheader("Live Check History & Reports")
    conn = sqlite3.connect(DB_PATH)
    hist_df = pd.read_sql_query(
        "SELECT timestamp, message_preview, risk_score, risk_level, signals FROM check_history ORDER BY id DESC",
        conn,
    )
    phone_df = pd.read_sql_query(
        "SELECT phone, report_count, scam_type FROM phone_reports ORDER BY report_count DESC",
        conn,
    )
    conn.close()

    if not hist_df.empty:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Messages Checked", len(hist_df))
        c2.metric("High Risk Detected", int((hist_df["risk_level"] == "High Risk").sum()))
        c3.metric("Safe Messages", int((hist_df["risk_level"] == "Safe").sum()))

        st.write("**Risk Level Breakdown**")
        st.bar_chart(hist_df["risk_level"].value_counts())

        st.write("**Recent Message Checks**")
        st.dataframe(hist_df, width="stretch")

        csv_data = hist_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Check History (CSV)",
            data=csv_data,
            file_name="scam_shield_history.csv",
            mime="text/csv",
        )
    else:
        st.info("No messages analyzed yet. Go to **Check Message** tab and analyze a message to see live charts here!")

    st.write("**Reported Phone Numbers Database**")
    st.dataframe(phone_df, width="stretch")
    if not phone_df.empty:
        st.bar_chart(phone_df.groupby("scam_type")["report_count"].sum())
