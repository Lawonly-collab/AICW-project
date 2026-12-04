import io
import json

import pandas as pd
import streamlit as st
from PIL import Image

import Safeface as core

st.set_page_config(page_title="SafeFace", page_icon="🛡️", layout="wide")

st.sidebar.title("🛡️ SafeFace")
st.sidebar.caption("Detect • Takedown • Support")
page = st.sidebar.radio("Navigate", [
    "🏠 Dashboard", "🔍 Detect & Match", "📦 Evidence & Takedown",
    "💜 Victim Support", "📂 Case Tracker"])
st.sidebar.info("Images are analysed in memory. Only hashes and reports are stored, never the image.")

if "ctx" not in st.session_state:
    st.session_state.ctx = {}  # holds current image, detection, evidence
ctx = st.session_state.ctx

# ---------------------------------------------------------------- Dashboard
if page == "🏠 Dashboard":
    st.title("SafeFace")
    st.subheader("AI-powered defence against deepfake-based gender-based violence")
    rows = core.list_cases()
    df = pd.DataFrame(rows, columns=["Case", "Created", "Platform", "URL", "AI Risk", "Triage", "Status"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total cases", len(df))
    c2.metric("High-risk media", int((df["AI Risk"] == "HIGH").sum()) if len(df) else 0)
    c3.metric("Removed", int((df["Status"] == "Removed").sum()) if len(df) else 0)
    c4.metric("Open", int((df["Status"] != "Removed").sum()) if len(df) else 0)
    if len(df):
        st.bar_chart(df["Platform"].value_counts())
    st.markdown("""**Workflow:** 1) Detect → 2) Hash & match → 3) Evidence pack →
    4) Takedown notice → 5) Victim support → 6) Track until removed.""")

# ---------------------------------------------------------------- Detect
elif page == "🔍 Detect & Match":
    st.title("🔍 Deepfake Detection & Re-upload Matching")
    up = st.file_uploader("Upload suspicious image", type=["jpg", "jpeg", "png", "webp"])
    if up:
        data = up.getvalue()
        img = Image.open(io.BytesIO(data))
        col1, col2 = st.columns([1, 1])
        col1.image(img, caption="Uploaded (not stored)", use_container_width=True)
        with st.spinner("Analysing…"):
            det = core.detect(img)
            matches = core.match_registry(img)
        ctx.update(data=data, img=img, det=det)
        col2.metric("Deepfake risk", f"{det['risk_level']}", f"score {det['risk_score']}")
        col2.progress(min(det["risk_score"], 1.0))
        col2.json({k: v for k, v in det.items() if k not in ("risk_level", "risk_score")})
        if det["risk_level"] == "HIGH":
            st.error("High likelihood of manipulation. Go to *Evidence & Takedown*.")
        elif det["risk_level"] == "MEDIUM":
            st.warning("Possible manipulation. Preserve evidence and get expert review.")
        else:
            st.success("No strong signals, but this does not prove authenticity.")
        st.subheader("Known-abuse registry matches")
        if matches:
            st.error(f"Matches {len(matches)} previously reported item(s): {matches}")
        else:
            st.info("No matches in registry.")

# ---------------------------------------------------------------- Evidence
elif page == "📦 Evidence & Takedown":
    st.title("📦 Evidence Package & Takedown Notice")
    if "img" not in ctx:
        st.warning("Upload an image in *Detect & Match* first.")
        st.stop()
    c1, c2 = st.columns(2)
    platform = c1.selectbox("Platform", list(core.PLATFORM_CHANNELS))
    url = c2.text_input("URL where content appears", "https://")
    name = c1.text_input("Complainant name (or authorised representative)")
    contact = c2.text_input("Contact email / phone")
    st.caption("Reporting route: " + core.PLATFORM_CHANNELS[platform])
    add_reg = st.checkbox("Add hashes to registry to detect re-uploads", True)
    if st.button("Generate evidence + notice", type="primary"):
        ev = core.build_evidence(ctx["data"], ctx["img"], ctx["det"], url, platform)
        cid = core.create_case(platform, url, ev, ctx.get("triage", "N/A"), add_reg)
        ctx["ev"], ctx["cid"] = ev, cid
        st.success(f"Case created: {cid}")
    if "ev" in ctx:
        st.subheader("Evidence package")
        st.json(ctx["ev"])
        st.download_button("⬇ Evidence JSON", json.dumps(ctx["ev"], indent=2, default=str),
                           f"{ctx['cid']}_evidence.json")
        notice = core.takedown_notice(platform, url, ctx["ev"], name or "[Name]", contact or "[Contact]")
        st.subheader("Takedown notice")
        st.text_area("Copy / edit", notice, height=420)
        st.download_button("⬇ Notice (.txt)", notice, f"{ctx['cid']}_notice.txt")
        st.caption("Legal references are informational. Confirm with a lawyer or legal-aid service.")

# ---------------------------------------------------------------- Support
elif page == "💜 Victim Support":
    st.title("💜 Victim Support & Safety Triage")
    st.write("You are not at fault. Answer a few questions so we can suggest next steps.")
    a = {
        "sexual_content": st.checkbox("The image/video is sexual or nude"),
        "threat_or_extortion": st.checkbox("Someone is threatening or demanding money/favours"),
        "spreading_fast": st.checkbox("It is spreading on multiple platforms/groups"),
        "know_perpetrator": st.checkbox("I know or suspect who made/shared it"),
        "minor_involved": st.checkbox("The person depicted is under 18"),
        "self_harm_thoughts": st.checkbox("I am feeling unsafe or having thoughts of harming myself"),
    }
    if st.button("Get my plan", type="primary"):
        t = core.triage(a)
        ctx["triage"] = t["level"]
        {"CRITICAL": st.error, "HIGH": st.warning, "MODERATE": st.info}[t["level"]](
            f"Priority: {t['level']}")
        st.subheader("Recommended steps")
        for i, s in enumerate(t["steps"], 1):
            st.markdown(f"**{i}.** {s}")
        st.subheader("Help & resources")
        for n, d in t["resources"]:
            st.markdown(f"- **{n}**: {d}")

# ---------------------------------------------------------------- Tracker
else:
    st.title("📂 Case Tracker")
    rows = core.list_cases()
    if not rows:
        st.info("No cases yet.")
    else:
        df = pd.DataFrame(rows, columns=["Case", "Created", "Platform", "URL", "AI Risk", "Triage", "Status"])
        st.dataframe(df, use_container_width=True)
        c1, c2 = st.columns(2)
        cid = c1.selectbox("Case", df["Case"])
        status = c2.selectbox("New status", ["Reported", "Notice sent", "Escalated", "Removed", "FIR filed"])
        if st.button("Update status"):
            core.update_status(cid, status)
            st.rerun()