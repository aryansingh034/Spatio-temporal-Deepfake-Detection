"""
streamlit_app.py  -  Deepfake Detection Frontend
CViT2 (face-swap) + ViT (AI-generated) dual detection
"""

import base64
import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Deepfake Detection",
    page_icon="🎭",
    layout="centered",
)

st.markdown("""
<style>
    .verdict-fake {
        background: linear-gradient(135deg, #ff4b4b22, #ff4b4b11);
        border: 2px solid #ff4b4b;
        border-radius: 12px;
        padding: 20px 28px;
        text-align: center;
        margin-bottom: 10px;
    }
    .verdict-real {
        background: linear-gradient(135deg, #00c85322, #00c85311);
        border: 2px solid #00c853;
        border-radius: 12px;
        padding: 20px 28px;
        text-align: center;
        margin-bottom: 10px;
    }
    .verdict-label {
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: 2px;
        margin: 0;
    }
    .verdict-conf {
        font-size: 1rem;
        opacity: 0.8;
        margin-top: 4px;
    }
    .verdict-sub {
        font-size: 0.8rem;
        opacity: 0.6;
        margin-top: 4px;
    }
    .section-title {
        font-size: 1rem;
        font-weight: 600;
        margin-bottom: 6px;
        color: #aaa;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .model-badge {
        display: inline-block;
        background: #333;
        border-radius: 6px;
        padding: 2px 10px;
        font-size: 0.75rem;
        color: #ccc;
        margin-top: 6px;
    }
</style>
""", unsafe_allow_html=True)


def verdict_card(label: str, confidence: float, title: str, model_name: str):
    """Render a verdict card for a single model's prediction."""
    pct       = confidence * 100
    is_fake   = label in ("FAKE", "Deepfake")
    color_cls = "verdict-fake" if is_fake else "verdict-real"
    verdict   = "FAKE / AI GENERATED" if is_fake else "REAL"

    st.markdown(f"""
    <div class="{color_cls}">
        <p style="font-size:0.85rem; opacity:0.7; margin:0 0 4px 0;">{title}</p>
        <p class="verdict-label">{verdict}</p>
        <p class="verdict-conf">Confidence: <strong>{pct:.1f}%</strong></p>
        <span class="model-badge">{model_name}</span>
    </div>
    """, unsafe_allow_html=True)


def combined_verdict(label: str, ai_label: str) -> tuple:
    """
    Combine CViT2 and ViT predictions into a final verdict.
    If either model says fake, final = FAKE.
    """
    cvit_fake = label == "FAKE"
    ai_fake   = ai_label == "Deepfake" if ai_label else False

    if cvit_fake and ai_fake:
        return "FAKE", "Both models agree this is FAKE / AI-generated.", "verdict-fake"
    elif cvit_fake:
        return "FAKE", "CViT2 detected face-swap manipulation.", "verdict-fake"
    elif ai_fake:
        return "FAKE", "ViT detector flagged AI-generated content.", "verdict-fake"
    else:
        return "REAL", "Both models agree this appears REAL.", "verdict-real"


# ── Title ──────────────────────────────────────────────────────────────────
st.title("Deepfake Detection System")
st.caption("CViT2 (face-swap)  +  ViT AI Detector  |  Celeb-DF v2  |  Grad-CAM XAI")
st.divider()

# ── Upload ─────────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">Upload Video</div>', unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    label=" ", type=["mp4", "avi", "mov"], label_visibility="collapsed"
)
show_xai = st.toggle("Generate Grad-CAM Heatmap", value=True)

if uploaded_file:
    st.markdown('<div class="section-title">Preview</div>', unsafe_allow_html=True)
    st.video(uploaded_file)
    st.divider()

    if st.button("Analyse Video", type="primary", use_container_width=True):

        with st.spinner("Running CViT2 + ViT inference...  (first run downloads ViT model ~340MB)"):
            try:
                uploaded_file.seek(0)
                resp = requests.post(
                    f"{API_BASE}/predict",
                    files={"file": (uploaded_file.name, uploaded_file, uploaded_file.type)},
                    params={"explain": str(show_xai).lower()},
                    timeout=600,
                )
                resp.raise_for_status()
            except requests.exceptions.ConnectionError:
                st.error("Cannot reach backend - is FastAPI running on port 8000?")
                st.stop()
            except requests.exceptions.Timeout:
                st.error("Request timed out. Try a shorter video.")
                st.stop()
            except requests.exceptions.HTTPError as e:
                st.error(f"Backend error {e.response.status_code}: {e.response.text}")
                st.stop()

        result        = resp.json()
        label         = result.get("label", "UNKNOWN")
        confidence    = result.get("confidence", 0.0)
        elapsed       = result.get("time_taken_sec")
        ai_label      = result.get("ai_label")
        ai_confidence = result.get("ai_confidence", 0.0)
        ai_fake_votes = result.get("ai_fake_votes", 0)
        ai_real_votes = result.get("ai_real_votes", 0)

        # ── Combined final verdict ────────────────────────────────────────────
        final_label, final_reason, final_color = combined_verdict(label, ai_label)

        st.markdown(f"""
        <div class="{final_color}" style="border-width:3px; padding:24px;">
            <p style="font-size:0.85rem; opacity:0.7; margin:0 0 4px 0;">FINAL VERDICT</p>
            <p class="verdict-label" style="font-size:2.6rem;">{final_label}</p>
            <p class="verdict-conf">{final_reason}</p>
        </div>
        """, unsafe_allow_html=True)

        if elapsed:
            st.caption(f"Analysis completed in {elapsed:.2f} s")

        # ── Individual model results ──────────────────────────────────────────
        st.divider()
        st.markdown('<div class="section-title">Individual Model Results</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            verdict_card(
                label      = label,
                confidence = confidence,
                title      = "Face-Swap Detection",
                model_name = "CViT2 (CNN + Transformer)"
            )

        with col2:
            if ai_label:
                verdict_card(
                    label      = ai_label,
                    confidence = ai_confidence,
                    title      = "AI-Generated Detection",
                    model_name = "ViT (Hugging Face)"
                )
                st.caption(f"Frame votes: {ai_fake_votes} fake / {ai_real_votes} real")
            else:
                st.info("AI detection result unavailable.")

        # ── Confidence bars ───────────────────────────────────────────────────
        st.divider()
        st.markdown('<div class="section-title">Confidence Scores</div>', unsafe_allow_html=True)

        st.write("CViT2 — Face-swap detection")
        col1, col2 = st.columns([3, 1])
        with col1:
            st.progress(confidence)
        with col2:
            st.metric("", f"{confidence*100:.1f}%")

        if ai_label and ai_confidence:
            st.write("ViT — AI-generated detection")
            col1, col2 = st.columns([3, 1])
            with col1:
                st.progress(ai_confidence)
            with col2:
                st.metric("", f"{ai_confidence*100:.1f}%")

        # ── Grad-CAM heatmap video ────────────────────────────────────────────
        job_id = result.get("job_id")
        if show_xai and job_id:
            st.divider()
            st.markdown('<div class="section-title">Grad-CAM Heatmap</div>', unsafe_allow_html=True)
            st.caption(
                "Red/yellow = high CViT2 activation (manipulated regions).  "
                "Blue = low activation.  Overlaid on all detected faces per frame."
            )

            with st.spinner("Loading heatmap video..."):
                try:
                    vresp       = requests.get(f"{API_BASE}/xai-video/{job_id}", timeout=120)
                    vresp.raise_for_status()
                    video_bytes = vresp.content
                except Exception as e:
                    st.warning(f"Could not load heatmap video: {e}")
                    video_bytes = None

            if video_bytes and len(video_bytes) > 1000:
                b64 = base64.b64encode(video_bytes).decode("utf-8")
                st.markdown(f"""
                <video controls autoplay loop playsinline
                       style="width:100%; border-radius:10px; margin-top:8px;">
                    <source src="data:video/mp4;base64,{b64}" type="video/mp4">
                </video>
                """, unsafe_allow_html=True)

                st.download_button(
                    label="Download Heatmap Video",
                    data=video_bytes,
                    file_name="gradcam_heatmap.mp4",
                    mime="video/mp4",
                )
            elif video_bytes is not None:
                st.error("Heatmap video is empty. Check FastAPI logs.")

        elif show_xai and not job_id:
            st.info("Heatmap requested but no job_id returned.")

else:
    st.info("Upload an MP4, AVI, or MOV file to get started.")