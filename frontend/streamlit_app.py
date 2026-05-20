"""
streamlit_app.py  -  Deepfake Detection Frontend
Deepfake Face Detection in Videos using CViT: A CNN-Transformer Hybrid Approach
CViT2 detection | Grad-CAM XAI | Frame Gallery | Confidence Chart | Sidebar

FIXES vs original:
  - Removed full-video base64 preview (was crashing RAM on large files)
  - Use st.video() for preview (streams from disk, not RAM)
  - cv2 import moved to top-level, not inside button handler
  - Frame gallery paginates (10 frames at a time) instead of rendering all at once
  - session_state history stores only lightweight metadata, not base64 blobs
  - tempfile cleaned up with try/finally
  - Spinner scope narrowed
"""

import base64
import os
import tempfile

import cv2
import pandas as pd
import requests
import streamlit as st
from datetime import datetime

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Deepfake Face Detection — CViT",
    page_icon="🎭",
    layout="wide",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .verdict-fake {
        background: linear-gradient(135deg, #ff4b4b22, #ff4b4b11);
        border: 2px solid #ff4b4b; border-radius: 12px;
        padding: 20px 28px; text-align: center; margin-bottom: 10px;
    }
    .verdict-real {
        background: linear-gradient(135deg, #00c85322, #00c85311);
        border: 2px solid #00c853; border-radius: 12px;
        padding: 20px 28px; text-align: center; margin-bottom: 10px;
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
    .frame-label { font-size: 0.7rem; text-align: center; color: #aaa; margin-top: 2px; }
    .info-box {
        background: #1a1a2e; border-radius: 10px; padding: 14px 16px;
        margin-bottom: 10px; border-left: 3px solid #7c83fd;
    }
    .info-box p { margin: 0; font-size: 0.85rem; }
    .info-box .label { color: #aaa; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 1px; }
    .stat-box {
        background: #12122a; border-radius: 8px;
        padding: 10px 14px; margin-bottom: 8px; text-align: center;
    }
    .stat-number { font-size: 1.6rem; font-weight: 800; margin: 0; }
    .stat-label  { font-size: 0.72rem; color: #aaa; text-transform: uppercase; letter-spacing: 1px; }
    .stExpander  { border: 1px solid #24243a; border-radius: 14px; background: #11111b; }
    /* Preview / output videos — avoid full-viewport height */
    div[data-testid="stVideo"] {
        max-width: min(720px, 100%);
        margin-left: auto;
        margin-right: auto;
    }
    div[data-testid="stVideo"] video {
        max-height: 340px !important;
        width: 100% !important;
        object-fit: contain !important;
        background: #0a0a0f;
        border-radius: 10px;
    }
    /* Some Streamlit builds wrap the player differently */
    div[data-testid="stVideo"] iframe {
        max-height: 340px;
        border-radius: 10px;
    }
    /* Frame gallery — keep pairs readable without full-screen scroll */
    .frame-pair-wrap {
        max-width: 920px;
        margin: 0 auto 10px auto;
    }
    .frame-pair-wrap img.frame-gallery-img {
        max-height: 200px;
        width: auto;
        max-width: 100%;
        height: auto;
        object-fit: contain;
        display: block;
        margin: 0 auto;
        vertical-align: middle;
    }
    .frame-pair-row {
        display: flex;
        flex-wrap: wrap;
        gap: 12px;
        align-items: flex-start;
        justify-content: center;
    }
    .frame-pair-cell {
        flex: 1 1 280px;
        min-width: 0;
        max-width: 460px;
    }
</style>
""", unsafe_allow_html=True)


# ── Session state init ──────────────────────────────────────────────────────
for key, default in [
    ("history",        []),
    ("total_videos",   0),
    ("total_fakes",    0),
    ("total_time",     0.0),
    ("total_conf_sum", 0.0),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ── Helpers ─────────────────────────────────────────────────────────────────
def verdict_card(label, confidence, title, model_name):
    pct       = confidence * 100
    is_fake   = label in ("FAKE", "Deepfake")
    color_cls = "verdict-fake" if is_fake else "verdict-real"
    verdict   = "FAKE" if is_fake else "REAL"
    st.markdown(f"""
    <div class="{color_cls}">
        <p style="font-size:0.85rem;opacity:0.7;margin:0 0 4px 0;">{title}</p>
        <p class="verdict-label">{verdict}</p>
        <p class="verdict-conf">Confidence: <strong>{pct:.1f}%</strong></p>
        <span class="model-badge">{model_name}</span>
    </div>
    """, unsafe_allow_html=True)


def combined_verdict(label, _ai_label):
    if label == "FAKE":
        return "FAKE", "CViT2 detected deepfake content.", "verdict-fake"
    return "REAL", "CViT2 found no evidence of deepfake content.", "verdict-real"


def render_confidence_chart(frame_confidences):
    st.markdown('<div class="section-title">CViT2 Confidence Over Frames</div>', unsafe_allow_html=True)
    st.caption(
        "Per-frame fake confidence from CViT2. Values above 0.75 indicate the frame is suspected fake. "
        "Final verdict uses temporal modelling across all frames — individual scores alone don't decide the result."
    )
    n = len(frame_confidences)
    if n == 0:
        st.info("No per-frame data available.")
        return
    df = pd.DataFrame({
        "Frame":                   list(range(1, n + 1)),
        "CViT2 Confidence":        frame_confidences,
        "Decision Boundary (0.75)": [0.75] * n,
    }).set_index("Frame")
    st.line_chart(df, height=220)


def render_frame_gallery(raw_frames, heatmap_frames, frame_confidences):
    """Paginated gallery — only renders PAGE_SIZE frames at a time."""
    PAGE_SIZE = 10

    st.markdown('<div class="section-title">Frame-by-Frame Analysis</div>', unsafe_allow_html=True)

    if not raw_frames:
        st.info("No frames available.")
        return

    total_frames = len(raw_frames)

    if frame_confidences:
        fake_count = sum(1 for c in frame_confidences if c > 0.75)
        real_count = total_frames - fake_count
        st.markdown(f"""
        <div style="background:#1e1e2e;border-radius:8px;padding:10px 16px;margin-bottom:10px;">
            <b>CViT2 Frame Summary:</b>&nbsp;
            <span style="color:#ff4b4b;">&#9632; {fake_count} suspected fake</span>&nbsp;|&nbsp;
            <span style="color:#00c853;">&#9632; {real_count} appear real</span>
            <br/><span style="font-size:0.8rem;opacity:0.7;">
            Final verdict uses transformer temporal modelling — individual frame scores are indicative only.
            </span>
        </div>""", unsafe_allow_html=True)

    st.caption("Left = original frame.  Right = CViT2 Grad-CAM heatmap.  Red border = frame suspected fake.")

    total_pages = (total_frames + PAGE_SIZE - 1) // PAGE_SIZE
    page = st.number_input(
        f"Page (1–{total_pages})", min_value=1, max_value=total_pages,
        value=1, step=1, key="gallery_page"
    ) - 1  # 0-indexed

    start = page * PAGE_SIZE
    end   = min(start + PAGE_SIZE, total_frames)

    have_heatmap = len(heatmap_frames) > 0

    for i in range(start, end):
        cvit_conf    = frame_confidences[i] if i < len(frame_confidences) else None
        cvit_fake    = cvit_conf is not None and cvit_conf > 0.75
        border_color = "#ff4b4b" if cvit_fake else "#00c853"
        conf_str     = f"{cvit_conf*100:.1f}%" if cvit_conf is not None else "N/A"
        bar_w        = int((cvit_conf or 0) * 100)
        bar_color    = "#ff4b4b" if bar_w >= 50 else "#f0a500"

        st.markdown(
            f'<div style="background:#1a1a2e;border-radius:8px;padding:10px 14px;margin:10px 0 6px 0;">'
            f'<span style="font-weight:700;font-size:0.9rem;">Frame {i+1}</span>'
            f'<div style="margin-top:8px;max-width:400px;">'
            f'<span style="font-size:0.75rem;color:#aaa;text-transform:uppercase;letter-spacing:1px;">CViT2 Suspicion</span>'
            f'<div style="background:#2a2a3e;border-radius:4px;height:14px;margin-top:4px;">'
            f'<div style="background:{bar_color};width:{bar_w}%;height:100%;border-radius:4px;"></div>'
            f'</div>'
            f'<span style="font-size:0.85rem;font-weight:700;color:{bar_color};">{conf_str}</span>'
            f'</div></div>',
            unsafe_allow_html=True
        )

        if have_heatmap:
            hm_src = heatmap_frames[i] if i < len(heatmap_frames) else raw_frames[i]
            st.markdown(
                f'<div class="frame-pair-wrap">'
                f'<div class="frame-pair-row">'
                f'<div class="frame-pair-cell">'
                f'<div style="border:2px solid {border_color};border-radius:8px;overflow:hidden;'
                f'background:#0a0a12;text-align:center;">'
                f'<img class="frame-gallery-img" src="data:image/jpeg;base64,{raw_frames[i]}" alt="Frame {i+1} original"/>'
                f'</div><p class="frame-label">Original Frame</p>'
                f'</div>'
                f'<div class="frame-pair-cell">'
                f'<div style="border:2px solid {border_color};border-radius:8px;overflow:hidden;'
                f'background:#0a0a12;text-align:center;">'
                f'<img class="frame-gallery-img" src="data:image/jpeg;base64,{hm_src}" alt="Frame {i+1} Grad-CAM"/>'
                f'</div><p class="frame-label">CViT2 Grad-CAM ({conf_str})</p>'
                f'</div>'
                f'</div></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="frame-pair-wrap" style="max-width:520px;">'
                f'<div style="border:2px solid {border_color};border-radius:8px;overflow:hidden;'
                f'background:#0a0a12;text-align:center;">'
                f'<img class="frame-gallery-img" src="data:image/jpeg;base64,{raw_frames[i]}" '
                f'alt="Frame {i+1}"/>'
                f'</div><p class="frame-label">Original (enable heatmap toggle)</p>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown(
            "<hr style='margin:10px 0 6px 0;border:none;border-top:1px solid #2a2a3a;'>",
            unsafe_allow_html=True,
        )


def get_video_metadata(file_bytes, suffix):
    """Write to a temp file, read metadata with cv2, clean up."""
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    try:
        tmp.write(file_bytes)
        tmp.close()
        cap = cv2.VideoCapture(tmp.name)
        fps = cap.get(cv2.CAP_PROP_FPS)
        fw  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        fh  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fc  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
    finally:
        os.unlink(tmp.name)
    dur = fc / fps if fps > 0 else 0
    return fps, fw, fh, fc, dur


# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎭 Deepfake Detection")
    st.caption("Final Year Major Project")
    st.divider()

    st.markdown("### 🧠 Detection Model — CViT2")
    for label, value in [
        ("Architecture",      "CNN + Vision Transformer (Hybrid)"),
        ("Training Dataset",  "Celeb-DF v2 (590 real + 590 fake videos)"),
        ("Accuracy",          "85.56% | Fake Recall: 0.98 | AUC: 0.90"),
        ("Task",              "Facial-deepfake detection in videos"),
        ("XAI Method",        "Grad-CAM on last Conv2d layer"),
        ("Face Detection",    "MTCNN — 224 × 224 face crops"),
    ]:
        st.markdown(f'<div class="info-box"><p class="label">{label}</p><p>{value}</p></div>',
                    unsafe_allow_html=True)

    st.divider()
    st.markdown("### ⚙️ System")
    for label, value in [
        ("Device",        "CPU (PyTorch)"),
        ("Face Detection","MTCNN (facenet-pytorch)"),
        ("Backend",       "FastAPI + Uvicorn"),
        ("Frontend",      "Streamlit"),
        ("Version",       "v3.0 — CViT2 + Grad-CAM XAI"),
    ]:
        st.markdown(f'<div class="info-box"><p class="label">{label}</p><p>{value}</p></div>',
                    unsafe_allow_html=True)

    st.divider()
    st.markdown("### 📊 Session Statistics")

    total    = st.session_state.total_videos
    fakes    = st.session_state.total_fakes
    reals    = total - fakes
    avg_time = st.session_state.total_time / total if total else 0
    avg_conf = st.session_state.total_conf_sum / total if total else 0

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f'<div class="stat-box"><p class="stat-number">{total}</p><p class="stat-label">Videos</p></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="stat-box"><p class="stat-number" style="color:#ff4b4b;">{fakes}</p><p class="stat-label">Fakes</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="stat-box"><p class="stat-number" style="color:#00c853;">{reals}</p><p class="stat-label">Real</p></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="stat-box"><p class="stat-number">{avg_time:.1f}s</p><p class="stat-label">Avg Time</p></div>', unsafe_allow_html=True)

    if total:
        st.markdown(f"""
        <div class="info-box" style="margin-top:8px;">
            <p class="label">Fake Detection Rate</p>
            <p style="font-size:1.2rem;font-weight:700;color:#ff4b4b;">{fakes/total*100:.1f}%</p>
        </div>
        <div class="info-box">
            <p class="label">Avg Confidence</p>
            <p style="font-size:1.2rem;font-weight:700;">{avg_conf*100:.1f}%</p>
        </div>""", unsafe_allow_html=True)

        if st.button("Clear Session", use_container_width=True):
            for k, v in [("history",[]),("total_videos",0),("total_fakes",0),("total_time",0.0),("total_conf_sum",0.0)]:
                st.session_state[k] = v
            st.rerun()
    else:
        st.caption("No videos analysed yet.")


# ── Title ────────────────────────────────────────────────────────────────────
st.title("🎭 Deepfake Face Detection in Videos")
st.caption("Deepfake Face Detection in Videos using CViT: A CNN–Transformer Hybrid Approach  |  Celeb-DF v2  |  Grad-CAM XAI")
st.divider()

# ── Upload ────────────────────────────────────────────────────────────────────
left, right = st.columns([2, 1])
with left:
    st.markdown('<div class="section-title">Upload Video</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        label=" ", type=["mp4", "avi", "mov"], label_visibility="collapsed"
    )
with right:
    show_xai = st.toggle("Generate Heatmaps (Grad-CAM)", value=True)
    st.caption("Adds ~30–60 s on CPU")

if uploaded_file:
    # ── Preview — use st.video(), NOT base64 encode ──────────────────────────
    st.markdown('<div class="section-title">Preview</div>', unsafe_allow_html=True)
    _pv_l, _pv_c, _pv_r = st.columns([1, 2.4, 1])
    with _pv_c:
        st.markdown(
            '<div style="height:3px;background:linear-gradient(90deg,#5c63d4,#00a86b);'
            'border-radius:3px;margin:0 0 10px 0;opacity:0.9;"></div>',
            unsafe_allow_html=True,
        )
        st.video(uploaded_file)  # streams directly, no RAM blowup

    # ── Video Metadata ──────────────────────────────────────────────────────
    uploaded_file.seek(0)
    file_bytes = uploaded_file.read()
    suffix     = os.path.splitext(uploaded_file.name)[1]
    fps, fw, fh, fc, dur = get_video_metadata(file_bytes, suffix)

    size_mb  = len(file_bytes) / (1024 ** 2)
    mins, secs = int(dur // 60), int(dur % 60)
    ext      = suffix.upper().replace(".", "")

    st.markdown('<div class="section-title">Video Metadata</div>', unsafe_allow_html=True)
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Duration",   f"{mins:02d}:{secs:02d}")
    m2.metric("Resolution", f"{fw} × {fh}")
    m3.metric("FPS",        f"{fps:.1f}")
    m4.metric("Frames",     f"{fc:,}")
    m5.metric("File Size",  f"{size_mb:.1f} MB")
    m6.metric("Format",     ext)

    st.divider()

    if st.button("Analyse Video", type="primary", use_container_width=True):
        with st.spinner("Running CViT2 inference and Grad-CAM generation…"):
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
                st.error("Cannot reach backend — is FastAPI running on port 8000?")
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
        elapsed              = result.get("time_taken_sec", 0.0)
        frame_confidences    = result.get("frame_confidences", [])
        ai_label             = result.get("ai_label")
        ai_frame_confidences = result.get("ai_frame_confidences", [])
        raw_frames           = result.get("raw_frames", [])
        heatmap_frames       = result.get("heatmap_frames", [])
        vit_heatmap_frames   = result.get("vit_heatmap_frames", [])
        job_id               = result.get("job_id")

        final_label, final_reason, final_color = combined_verdict(label, ai_label)

        # Update stats
        st.session_state.total_videos   += 1
        st.session_state.total_time     += elapsed or 0
        st.session_state.total_conf_sum += confidence
        if final_label == "FAKE":
            st.session_state.total_fakes += 1

        # History — lightweight only, no base64 blobs
        st.session_state.history.append({
            "file":       uploaded_file.name,
            "cvit2":      label,
            "confidence": f"{confidence*100:.1f}%",
            "final":      final_label,
            "time":       f"{elapsed:.1f}s" if elapsed else "N/A",
            "timestamp":  datetime.now().strftime("%H:%M:%S"),
        })

        # ── Final verdict ────────────────────────────────────────────────
        st.markdown(f"""
        <div class="{final_color}" style="border-width:3px;padding:24px;">
            <p style="font-size:0.85rem;opacity:0.7;margin:0 0 4px 0;">FINAL VERDICT</p>
            <p class="verdict-label" style="font-size:2.6rem;">{final_label}</p>
            <p class="verdict-conf">{final_reason}</p>
        </div>""", unsafe_allow_html=True)

        if elapsed:
            st.caption(f"Analysis completed in {elapsed:.2f} s")

        st.divider()
        st.markdown('<div class="section-title">Model Result</div>', unsafe_allow_html=True)
        verdict_card(label, confidence, "Face-Swap Detection", "CViT2 (CNN + Vision Transformer)")

        st.divider()
        render_confidence_chart(frame_confidences)

        st.divider()
        with st.expander("Frame-by-Frame Analysis", expanded=False):
            render_frame_gallery(raw_frames, heatmap_frames, frame_confidences)

        # ── Heatmap video ─────────────────────────────────────────────────
        if show_xai and job_id:
            st.divider()
            with st.expander("Grad-CAM Heatmap Video", expanded=False):
                st.caption(
                    "Red/yellow = regions the model focused on most. "
                    "Blue = lower attention. Real videos can also show red/yellow areas."
                )
                with st.spinner("Loading heatmap video…"):
                    try:
                        vresp = requests.get(f"{API_BASE}/xai-video/{job_id}", timeout=120)
                        vresp.raise_for_status()
                        video_bytes = vresp.content
                    except Exception as e:
                        st.warning(f"Could not load heatmap video: {e}")
                        video_bytes = None

                if video_bytes and len(video_bytes) > 1000:
                    _hv_l, _hv_c, _hv_r = st.columns([1, 2.4, 1])
                    with _hv_c:
                        st.video(video_bytes)  # same size rules as preview (CSS)
                    st.download_button(
                        label="Download Heatmap Video",
                        data=video_bytes,
                        file_name="gradcam_heatmap.mp4",
                        mime="video/mp4",
                        use_container_width=True,
                    )
                elif video_bytes is not None:
                    st.error("Heatmap video is empty. Check FastAPI logs.")

        # ── Session history table ─────────────────────────────────────────
        if st.session_state.history:
            st.divider()
            st.markdown('<div class="section-title">Session History</div>', unsafe_allow_html=True)
            df = pd.DataFrame(st.session_state.history)

            def color_final(val):
                return f"color: {'#ff4b4b' if val == 'FAKE' else '#00c853'}; font-weight: bold"

            st.dataframe(
                df.style.applymap(color_final, subset=["final"]),
                use_container_width=True,
                hide_index=True,
            )

else:
    # ── Landing ────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="text-align:center;padding:40px 20px;">
        <p style="font-size:3rem;">🎭</p>
        <h2 style="font-weight:800;">Deepfake Face Detection in Videos</h2>
        <p style="font-size:1.1rem;opacity:0.7;max-width:600px;margin:0 auto 30px auto;">
            Upload a video to detect face-swap deepfakes using the CViT hybrid CNN–Transformer model.
            Get Grad-CAM heatmaps showing exactly which facial regions triggered the detection.
        </p>
    </div>""", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    steps = [
        ("📤", "Step 1", "Upload your MP4, AVI, or MOV video file"),
        ("🧠", "Step 2", "CViT2 analyses frames using CNN + Transformer"),
        ("🔍", "Step 3", "View verdict, heatmaps, and frame-by-frame analysis"),
    ]
    for col, (icon, title, desc) in zip([col1, col2, col3], steps):
        with col:
            st.markdown(f"""
            <div class="info-box" style="text-align:center;">
                <p style="font-size:2rem;margin:0;">{icon}</p>
                <p style="font-weight:700;margin:6px 0 4px 0;">{title}</p>
                <p style="color:#aaa;">{desc}</p>
            </div>""", unsafe_allow_html=True)
