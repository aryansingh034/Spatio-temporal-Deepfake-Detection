"""
streamlit_app.py  -  Deepfake Detection Frontend
CViT2 + ViT dual detection | Grad-CAM XAI | Frame Gallery | Confidence Chart
"""

import base64
import requests
import pandas as pd
import streamlit as st

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Deepfake Detection",
    page_icon="🎭",
    layout="wide",   # wide layout so chart + gallery have room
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
    .verdict-label { font-size: 2rem; font-weight: 800; letter-spacing: 2px; margin: 0; }
    .verdict-conf  { font-size: 1rem; opacity: 0.8; margin-top: 4px; }
    .section-title {
        font-size: 1rem; font-weight: 600; margin-bottom: 6px;
        color: #aaa; text-transform: uppercase; letter-spacing: 1px;
    }
    .model-badge {
        display: inline-block; background: #333; border-radius: 6px;
        padding: 2px 10px; font-size: 0.75rem; color: #ccc; margin-top: 6px;
    }
    .frame-label {
        font-size: 0.7rem; text-align: center; color: #aaa; margin-top: 2px;
    }
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────
def verdict_card(label, confidence, title, model_name):
    pct       = confidence * 100
    is_fake   = label in ("FAKE", "Deepfake")
    color_cls = "verdict-fake" if is_fake else "verdict-real"
    verdict   = "FAKE / AI GENERATED" if is_fake else "REAL"
    st.markdown(f"""
    <div class="{color_cls}">
        <p style="font-size:0.85rem;opacity:0.7;margin:0 0 4px 0;">{title}</p>
        <p class="verdict-label">{verdict}</p>
        <p class="verdict-conf">Confidence: <strong>{pct:.1f}%</strong></p>
        <span class="model-badge">{model_name}</span>
    </div>
    """, unsafe_allow_html=True)


def combined_verdict(label, ai_label):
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


def render_confidence_chart(frame_confidences: list, ai_frame_confidences: list, label: str):
    """
    Render a line chart showing per-frame fake confidence for both models.
    Includes a 0.5 decision boundary line.
    """
    st.markdown('<div class="section-title">Confidence Over Frames</div>', unsafe_allow_html=True)
    st.caption(
        "CViT2 (blue) = per-frame fake confidence from CNN+Transformer backbone. "
        "ViT (red) = per-frame confidence from HuggingFace AI detector. "
        "Values above 0.5 decision boundary indicate that frame is suspected fake. "
        "Note: CViT2 final verdict uses transformer temporal modeling across all frames, "
        "not just individual frame scores."
    )

    n = max(len(frame_confidences), len(ai_frame_confidences))
    if n == 0:
        st.info("No per-frame data available.")
        return

    # Pad BOTH arrays to the same length n so pandas does not complain
    cvit_padded = frame_confidences    + [None] * (n - len(frame_confidences))
    ai_padded   = ai_frame_confidences + [None] * (n - len(ai_frame_confidences))

    data = {"Frame": list(range(1, n + 1))}

    if frame_confidences:
        data["CViT2 (Face-Swap)"] = cvit_padded

    if ai_frame_confidences:
        data["ViT (AI-Generated)"] = ai_padded

    # Decision boundary line
    data["Decision Boundary (0.5)"] = [0.5] * n

    df = pd.DataFrame(data).set_index("Frame")
    st.line_chart(df, height=280)


def render_frame_gallery(raw_frames: list, heatmap_frames: list, vit_heatmap_frames: list, frame_confidences: list, ai_frame_confidences: list):
    """
    Show each sampled frame side by side: Original | Grad-CAM Heatmap.
    Border and badge color based on CViT2 per-frame confidence.
    """
    st.markdown('<div class="section-title">Frame-by-Frame Analysis (CViT2)</div>', unsafe_allow_html=True)

    # Count fake vs real frames for summary
    if frame_confidences:
        fake_count = sum(1 for c in frame_confidences if c > 0.5)
        real_count = len(frame_confidences) - fake_count
        st.markdown(
            f"""<div style="background:#1e1e2e;border-radius:8px;padding:10px 16px;margin-bottom:10px;">
            <b>CViT2 Frame Summary:</b> &nbsp;
            <span style="color:#ff4b4b;">&#9632; {fake_count} frames FAKE</span> &nbsp;|&nbsp;
            <span style="color:#00c853;">&#9632; {real_count} frames REAL</span>
            <br/>
            <span style="font-size:0.8rem;opacity:0.7;">
            Note: These badges show CViT2 per-frame confidence only.
            The final verdict combines CViT2 temporal modeling across all frames
            plus the ViT AI-detector result. Individual frame scores do not
            directly determine the final verdict.
            </span>
            </div>""",
            unsafe_allow_html=True
        )
    st.caption(
        "Left = original frame.  Right = Grad-CAM heatmap overlay (CViT2 activation).  "
        "Red border = CViT2 confidence > 0.5 for that frame."
    )

    if not raw_frames:
        st.info("No frames available.")
        return

    have_heatmap = len(heatmap_frames) > 0

    for i in range(len(raw_frames)):
        # CViT2 per-frame confidence
        cvit_conf      = frame_confidences[i] if frame_confidences and i < len(frame_confidences) else None
        cvit_fake      = cvit_conf is not None and cvit_conf > 0.5
        cvit_conf_str  = f"{cvit_conf*100:.1f}%" if cvit_conf is not None else "N/A"

        # ViT per-frame confidence
        ai_conf        = ai_frame_confidences[i] if ai_frame_confidences and i < len(ai_frame_confidences) else None
        ai_fake        = ai_conf is not None and ai_conf > 0.5
        ai_conf_str    = f"{ai_conf*100:.1f}%" if ai_conf is not None else "N/A"

        # Border based on combined: red if either model says fake
        either_fake   = cvit_fake or ai_fake
        border_color  = "#ff4b4b" if either_fake else "#00c853"

        # Frame header showing BOTH model scores
        st.markdown(
            f'<div style="background:#1a1a2e;border-radius:8px;padding:8px 14px;margin:10px 0 6px 0;">'
            f'<span style="font-weight:700;">Frame {i+1}</span> &nbsp;&nbsp;'
            f'<span style="font-size:0.85rem;">'
            f'CViT2: <span style="color:{"#ff4b4b" if cvit_fake else "#00c853"};font-weight:700;">'
            f'{"FAKE" if cvit_fake else "REAL"} ({cvit_conf_str})</span>'
            f' &nbsp;|&nbsp; '
            f'ViT: <span style="color:{"#ff4b4b" if ai_fake else "#00c853"};font-weight:700;">'
            f'{"FAKE" if ai_fake else "REAL"} ({ai_conf_str})</span>'
            f'</span></div>',
            unsafe_allow_html=True
        )

        have_vit_heatmap = len(vit_heatmap_frames) > 0

        if have_heatmap and have_vit_heatmap:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(
                    f'<div style="border:2px solid {border_color};border-radius:8px;overflow:hidden;">'
                    f'<img src="data:image/jpeg;base64,{raw_frames[i]}" style="width:100%;display:block;"/>'
                    f'</div><p class="frame-label">Original Frame</p>',
                    unsafe_allow_html=True
                )
            with col2:
                src = heatmap_frames[i] if i < len(heatmap_frames) else raw_frames[i]
                st.markdown(
                    f'<div style="border:2px solid {border_color};border-radius:8px;overflow:hidden;">'
                    f'<img src="data:image/jpeg;base64,{src}" style="width:100%;display:block;"/>'
                    f'</div><p class="frame-label">CViT2 Grad-CAM ({cvit_conf_str})</p>',
                    unsafe_allow_html=True
                )
            with col3:
                src = vit_heatmap_frames[i] if i < len(vit_heatmap_frames) else raw_frames[i]
                st.markdown(
                    f'<div style="border:2px solid {border_color};border-radius:8px;overflow:hidden;">'
                    f'<img src="data:image/jpeg;base64,{src}" style="width:100%;display:block;"/>'
                    f'</div><p class="frame-label">ViT Attention Rollout ({ai_conf_str})</p>',
                    unsafe_allow_html=True
                )
        elif have_heatmap:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(
                    f'<div style="border:2px solid {border_color};border-radius:8px;overflow:hidden;">'
                    f'<img src="data:image/jpeg;base64,{raw_frames[i]}" style="width:100%;display:block;"/>'
                    f'</div><p class="frame-label">Original Frame</p>',
                    unsafe_allow_html=True
                )
            with col2:
                src = heatmap_frames[i] if i < len(heatmap_frames) else raw_frames[i]
                st.markdown(
                    f'<div style="border:2px solid {border_color};border-radius:8px;overflow:hidden;">'
                    f'<img src="data:image/jpeg;base64,{src}" style="width:100%;display:block;"/>'
                    f'</div><p class="frame-label">CViT2 Grad-CAM ({cvit_conf_str})</p>',
                    unsafe_allow_html=True
                )
        else:
            st.markdown(
                f'<div style="border:2px solid {border_color};border-radius:8px;overflow:hidden;max-width:50%;">'
                f'<img src="data:image/jpeg;base64,{raw_frames[i]}" style="width:100%;display:block;"/>'
                f'</div><p class="frame-label">Original (enable heatmap toggle)</p>',
                unsafe_allow_html=True
            )

        st.markdown("<hr style='margin:8px 0;border-color:#222;'>", unsafe_allow_html=True)


# ── Title ──────────────────────────────────────────────────────────────────
st.title("Deepfake Detection System")
st.caption("CViT2 (face-swap)  +  ViT AI Detector  |  Celeb-DF v2  |  Grad-CAM XAI")
st.divider()

# ── Upload ─────────────────────────────────────────────────────────────────
left, right = st.columns([2, 1])

with left:
    st.markdown('<div class="section-title">Upload Video</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        label=" ", type=["mp4", "avi", "mov"], label_visibility="collapsed"
    )

with right:
    show_xai = st.toggle("Generate Grad-CAM Heatmap", value=True)
    st.caption("Heatmap adds ~20-30s on CPU")

if uploaded_file:
    st.markdown('<div class="section-title">Preview</div>', unsafe_allow_html=True)
    st.video(uploaded_file)
    st.divider()

    if st.button("Analyse Video", type="primary", use_container_width=True):

        with st.spinner("Running CViT2 + ViT inference...  (first run downloads ViT ~340MB)"):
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

        result               = resp.json()
        label                = result.get("label", "UNKNOWN")
        confidence           = result.get("confidence", 0.0)
        elapsed              = result.get("time_taken_sec")
        frame_confidences    = result.get("frame_confidences", [])
        ai_label             = result.get("ai_label")
        ai_confidence        = result.get("ai_confidence", 0.0)
        ai_fake_votes        = result.get("ai_fake_votes", 0)
        ai_real_votes        = result.get("ai_real_votes", 0)
        ai_frame_confidences = result.get("ai_frame_confidences", [])
        raw_frames           = result.get("raw_frames", [])
        heatmap_frames       = result.get("heatmap_frames", [])
        vit_heatmap_frames   = result.get("vit_heatmap_frames", [])

        # ── Final verdict ─────────────────────────────────────────────────
        final_label, final_reason, final_color = combined_verdict(label, ai_label)

        st.markdown(f"""
        <div class="{final_color}" style="border-width:3px; padding:24px;">
            <p style="font-size:0.85rem;opacity:0.7;margin:0 0 4px 0;">FINAL VERDICT</p>
            <p class="verdict-label" style="font-size:2.6rem;">{final_label}</p>
            <p class="verdict-conf">{final_reason}</p>
        </div>
        """, unsafe_allow_html=True)

        if elapsed:
            st.caption(f"Analysis completed in {elapsed:.2f} s")

        # ── Individual model cards ────────────────────────────────────────
        st.divider()
        st.markdown('<div class="section-title">Individual Model Results</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)

        with col1:
            verdict_card(label, confidence, "Face-Swap Detection", "CViT2 (CNN + Transformer)")

        with col2:
            if ai_label:
                verdict_card(ai_label, ai_confidence, "AI-Generated Detection", "ViT (Hugging Face)")
                st.caption(f"Frame votes: {ai_fake_votes} fake / {ai_real_votes} real")
            else:
                st.info("AI detection result unavailable.")

        # ── Confidence over frames chart ──────────────────────────────────
        st.divider()
        render_confidence_chart(frame_confidences, ai_frame_confidences, label)

        # ── Frame-by-frame gallery ────────────────────────────────────────
        st.divider()
        render_frame_gallery(raw_frames, heatmap_frames, vit_heatmap_frames, frame_confidences, ai_frame_confidences)

        # ── Grad-CAM heatmap video ────────────────────────────────────────
        job_id = result.get("job_id")
        if show_xai and job_id:
            st.divider()
            st.markdown('<div class="section-title">Grad-CAM Heatmap Video</div>', unsafe_allow_html=True)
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