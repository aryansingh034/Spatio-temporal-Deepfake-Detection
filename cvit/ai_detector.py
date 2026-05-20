"""
ai_detector.py
──────────────
ViT-based AI-generated content detector with Attention Rollout heatmap.
Model: prithivMLmods/Deep-Fake-Detector-v2-Model
"""

import cv2
import torch
import numpy as np
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor

MODEL_ID   = "prithivMLmods/Deep-Fake-Detector-v2-Model"
PATCH_SIZE = 16
IMG_SIZE   = 224

print("[AI-Detector] Loading ViT model...")
_processor = ViTImageProcessor.from_pretrained(MODEL_ID)
_model     = ViTForImageClassification.from_pretrained(
    MODEL_ID,
    output_attentions=True,   # enable attention outputs at config level
    attn_implementation="eager",  # force eager attention (not flash) so attentions are returned
)
_model.eval()
print("[AI-Detector] Model loaded.")


# ─────────────────────────────────────────────────────────────────
# Attention Rollout heatmap for ViT
# ─────────────────────────────────────────────────────────────────
def _attention_rollout(attentions: list) -> np.ndarray:
    """
    Compute attention rollout from all ViT transformer layers.
    Returns a (14x14) numpy array normalized to [0,1].
    This shows which image patches the ViT focused on.
    Reference: https://arxiv.org/abs/2005.00928
    """
    # attentions: list of (1, num_heads, seq_len, seq_len) per layer
    rollout = torch.eye(attentions[0].shape[-1])  # identity matrix

    for attn in attentions:
        # Average over heads
        attn_avg = attn.squeeze(0).mean(dim=0)   # (seq_len, seq_len)

        # Add residual connection and normalize
        attn_avg = attn_avg + torch.eye(attn_avg.shape[-1])
        attn_avg = attn_avg / attn_avg.sum(dim=-1, keepdim=True)

        rollout = torch.matmul(attn_avg, rollout)

    # Extract CLS token attention to all patches (skip first CLS token position)
    # rollout[0, 1:] = CLS attending to all 196 patches
    mask = rollout[0, 1:]                         # (196,)
    num_patches = int(mask.shape[0] ** 0.5)       # 14
    mask = mask.reshape(num_patches, num_patches)

    # Normalize to [0, 1]
    mask = mask - mask.min()
    mask = mask / (mask.max() + 1e-8)

    return mask.detach().cpu().numpy()


def _generate_vit_heatmap(bgr_frame: np.ndarray) -> np.ndarray:
    """
    Generate ViT attention rollout heatmap overlaid on the frame.
    Returns BGR numpy array same size as input.
    """
    rgb   = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    h, w  = bgr_frame.shape[:2]

    inputs = _processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = _model(**inputs, output_attentions=True)

    # Get attention maps from all layers
    if outputs.attentions is None:
        print("[ViT-XAI] WARNING: outputs.attentions is None - model not returning attentions")
        # Fallback: return plain frame with no heatmap
        return bgr_frame.copy()

    attentions = list(outputs.attentions)   # list of tensors per layer
    print(f"[ViT-XAI] Got {len(attentions)} attention layers, shape: {attentions[0].shape}")

    # Compute rollout
    mask = _attention_rollout(attentions)   # (14, 14)

    # Resize to original frame size
    mask_resized = cv2.resize(mask, (w, h))

    # Apply colormap
    heatmap = cv2.applyColorMap(np.uint8(255 * mask_resized), cv2.COLORMAP_JET)

    # Blend with original frame
    overlay = cv2.addWeighted(bgr_frame, 0.5, heatmap, 0.5, 0)

    return overlay   # BGR


# ─────────────────────────────────────────────────────────────────
# Single frame prediction
# ─────────────────────────────────────────────────────────────────
def predict_frame(bgr_frame: np.ndarray) -> dict:
    """
    Run AI-generated detection on a single BGR frame.
    Returns: { label, confidence }
    """
    rgb   = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)

    inputs = _processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = _model(**inputs)
        probs   = torch.softmax(outputs.logits, dim=1)[0]

    class_idx  = torch.argmax(probs).item()
    label      = _model.config.id2label[class_idx]
    confidence = probs[class_idx].item()

    return {"label": label, "confidence": round(confidence, 4)}


# ─────────────────────────────────────────────────────────────────
# Video prediction
# ─────────────────────────────────────────────────────────────────
def predict_video(video_path: str, num_frames: int = 10) -> dict:
    """
    Sample num_frames from video, run AI detection on each.
    Returns majority vote + per-frame breakdown.
    """
    cap          = cv2.VideoCapture(video_path)
    total        = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step         = max(1, total // num_frames)
    frame_idx    = 0
    results      = []

    while cap.isOpened() and len(results) < num_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            try:
                results.append(predict_frame(frame))
            except Exception as e:
                print(f"[AI-Detector] Frame {frame_idx} failed: {e}")
        frame_idx += 1

    cap.release()

    if not results:
        return {"label": "Unknown", "confidence": 0.0,
                "fake_votes": 0, "real_votes": 0, "frame_votes": []}

    # Raised threshold to 0.65 to reduce false positives on real videos.
    # Also require >= 60% of frames (not just >50%) to vote Deepfake.
    FAKE_THRESHOLD = 0.75
    MAJORITY_RATIO = 0.60

    fake_votes = sum(1 for r in results if r["label"] == "Deepfake" and r["confidence"] >= FAKE_THRESHOLD)
    real_votes = len(results) - fake_votes
    avg_conf   = round(sum(r["confidence"] for r in results) / len(results), 4)
    majority   = "Deepfake" if (fake_votes / len(results)) >= MAJORITY_RATIO else "Realism"

    print(f"[AI-Detector] Fake votes (conf>={FAKE_THRESHOLD}): {fake_votes}/{len(results)} — Label: {majority}")

    return {
        "label":       majority,
        "confidence":  avg_conf,
        "fake_votes":  fake_votes,
        "real_votes":  real_votes,
        "frame_votes": results,
    }


# ─────────────────────────────────────────────────────────────────
# ViT attention heatmap video
# ─────────────────────────────────────────────────────────────────
def generate_vit_xai_video(video_path: str, output_path: str, num_frames: int = 10):
    """
    Generate ViT attention rollout heatmap video.
    Each frame shows which patches the ViT focused on.
    Saved as H.264 MP4 via ffmpeg (same pipeline as CViT2 XAI).
    """
    import os
    import shutil
    import subprocess

    cap          = cv2.VideoCapture(video_path)
    total        = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step         = max(1, total // num_frames)
    frame_idx    = 0
    out_frames   = []
    processed    = 0

    while cap.isOpened() and processed < num_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % step == 0:
            try:
                overlay = _generate_vit_heatmap(frame)
            except Exception as e:
                print(f"[ViT-XAI] Frame {frame_idx} failed: {e}")
                overlay = frame.copy()

            # Burn-in label
            cv2.putText(overlay, "ViT Attention Rollout",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(overlay, f"Frame {processed + 1}/{num_frames}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (200, 200, 200), 1, cv2.LINE_AA)

            out_frames.append(overlay)
            processed += 1

        frame_idx += 1

    cap.release()

    if not out_frames:
        print("[ViT-XAI] No frames to write.")
        return

    h, w = out_frames[0].shape[:2]

    # Write MJPG AVI first
    tmp_avi = output_path.replace(".mp4", "_tmp.avi")
    writer  = cv2.VideoWriter(
        tmp_avi,
        cv2.VideoWriter_fourcc(*"MJPG"),
        2, (w, h)
    )
    for f in out_frames:
        writer.write(f)
    writer.release()

    # Re-encode to H.264 MP4
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        for p in [r"C:\ffmpeg\bin\ffmpeg.exe",
                  r"C:\Program Files\ffmpeg\bin\ffmpeg.exe"]:
            if os.path.isfile(p):
                ffmpeg = p
                break

    if ffmpeg:
        cmd = [ffmpeg, "-y", "-i", tmp_avi,
               "-vcodec", "libx264", "-profile:v", "baseline",
               "-level", "3.0", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", "-an", output_path]
        subprocess.run(cmd, stdout=subprocess.DEVNULL,
                       stderr=subprocess.PIPE, timeout=120)
    else:
        shutil.copy2(tmp_avi, output_path)

    if os.path.exists(tmp_avi):
        os.remove(tmp_avi)

    print(f"[ViT-XAI] Attention heatmap saved: {output_path}")