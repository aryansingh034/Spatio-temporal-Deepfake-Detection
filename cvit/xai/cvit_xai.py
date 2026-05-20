import torch
import cv2
import numpy as np
from facenet_pytorch import MTCNN
import subprocess
import os
import shutil

device = "cpu"
mtcnn  = MTCNN(keep_all=True, device=device)   # keep_all=True -> detect ALL faces per frame


# ─────────────────────────────────────────────
# Grad-CAM  (CPU-safe, hook-based)
# ─────────────────────────────────────────────
def generate_cvit_gradcam(model, input_tensor, original_image):
    model.eval()

    activations = []
    gradients   = []

    target_layer = None
    for layer in reversed(model.features):
        if isinstance(layer, torch.nn.Conv2d):
            target_layer = layer
            break

    if target_layer is None:
        raise RuntimeError("No Conv2d found in model.features")

    fh = target_layer.register_forward_hook(
        lambda m, i, o: activations.append(o)
    )
    bh = target_layer.register_full_backward_hook(
        lambda m, gi, go: gradients.append(go[0])
    )

    input_tensor = input_tensor.detach().requires_grad_(True)
    logits       = model(input_tensor)

    if logits.dim() == 1:
        logits = logits.unsqueeze(0)

    class_idx = torch.argmax(logits, dim=1).item()
    model.zero_grad()
    logits[0, class_idx].backward()

    fh.remove()
    bh.remove()

    act  = activations[0]
    grad = gradients[0]

    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam     = (weights * act).sum(dim=1).squeeze()
    cam     = torch.relu(cam)
    cam     = cam - cam.min()
    cam     = cam / (cam.max() + 1e-8)
    cam     = cam.detach().cpu().numpy()

    cam     = cv2.resize(cam, (original_image.shape[1], original_image.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)

    # original_image is RGB from MTCNN pipeline - convert to BGR for OpenCV
    original_bgr = cv2.cvtColor(original_image, cv2.COLOR_RGB2BGR)
    overlay      = cv2.addWeighted(original_bgr, 0.6, heatmap, 0.4, 0)
    return overlay   # BGR


# ─────────────────────────────────────────────
# Build per-frame heatmap video (multi-face)
# ─────────────────────────────────────────────
def generate_fullframe_xai_video(model, video_path, output_path, num_frames=10):

    cap          = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step         = max(1, total_frames // num_frames)

    frame_index      = 0
    frames_processed = 0
    output_frames    = []

    while cap.isOpened() and frames_processed < num_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_index % step != 0:
            frame_index += 1
            continue

        rgb          = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes, probs = mtcnn.detect(rgb)

        overlay_frame = frame.copy()

        if boxes is not None:
            num_faces = len(boxes)

            for face_idx, box in enumerate(boxes):

                # Skip low-confidence detections (e.g. false positives in background)
                if probs[face_idx] is not None and probs[face_idx] < 0.90:
                    continue

                x1, y1, x2, y2 = [int(v) for v in box]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)

                face_crop = rgb[y1:y2, x1:x2]
                if face_crop.size == 0:
                    continue

                face_resized = cv2.resize(face_crop, (224, 224))
                face_tensor  = (
                    torch.tensor(face_resized)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .float()
                    / 255.0
                )

                try:
                    face_heatmap_bgr = generate_cvit_gradcam(model, face_tensor, face_resized)
                except Exception as e:
                    print(f"[XAI] Grad-CAM failed frame {frame_index} face {face_idx}: {e}")
                    continue

                # Overlay heatmap back onto face region in full frame
                face_heatmap_resized         = cv2.resize(face_heatmap_bgr, (x2 - x1, y2 - y1))
                overlay_frame[y1:y2, x1:x2] = face_heatmap_resized

                # Draw bounding box around each face
                cv2.rectangle(overlay_frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

                # Label each face individually
                face_label = f"Face {face_idx + 1}"
                cv2.putText(overlay_frame, face_label,
                            (x1, max(y1 - 8, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

            # Burn-in info banner
            cv2.putText(overlay_frame, "Grad-CAM Heatmap",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(overlay_frame, f"Frame {frames_processed + 1}/{num_frames}  |  Faces: {num_faces}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
        else:
            # No face detected - use plain frame with note
            cv2.putText(overlay_frame, "Grad-CAM Heatmap",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(overlay_frame, f"Frame {frames_processed + 1}/{num_frames}  |  No face detected",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

        output_frames.append(overlay_frame)
        frames_processed += 1
        frame_index      += 1

    cap.release()

    if not output_frames:
        print("[XAI] No frames to write.")
        return

    height, width = output_frames[0].shape[:2]

    # Step 1: Write raw frames to a lossless MJPG AVI
    tmp_avi = output_path.replace(".mp4", "_tmp.avi")
    writer  = cv2.VideoWriter(
        tmp_avi,
        cv2.VideoWriter_fourcc(*"MJPG"),
        2,
        (width, height)
    )
    for f in output_frames:
        writer.write(f)
    writer.release()

    # Step 2: Re-encode to browser-compatible H.264 MP4 using ffmpeg
    success = _reencode_h264(tmp_avi, output_path)

    if os.path.exists(tmp_avi):
        os.remove(tmp_avi)

    if success:
        print(f"[XAI] H.264 MP4 saved: {output_path}")
    else:
        print("[XAI] ffmpeg failed - check PATH.")


# ─────────────────────────────────────────────
# ffmpeg H.264 re-encoder
# ─────────────────────────────────────────────
def _find_ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    for p in [r"C:\ffmpeg\bin\ffmpeg.exe",
              r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
              r"C:\Program Files (x86)\ffmpeg\bin\ffmpeg.exe"]:
        if os.path.isfile(p):
            return p
    return None


def _reencode_h264(src: str, dst: str) -> bool:
    ffmpeg = _find_ffmpeg()

    if ffmpeg is None:
        print("[XAI] ERROR: ffmpeg not found.")
        print("[XAI] Run: $env:Path += ';C:\\ffmpeg\\bin'  then restart FastAPI.")
        return False

    cmd = [
        ffmpeg, "-y",
        "-i",         src,
        "-vcodec",    "libx264",
        "-profile:v", "baseline",
        "-level",     "3.0",
        "-pix_fmt",   "yuv420p",
        "-movflags",  "+faststart",
        "-an",
        dst,
    ]

    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=120,
        )
        if result.returncode == 0:
            return True
        err = result.stderr.decode("utf-8", errors="replace")
        print(f"[XAI] ffmpeg error:\n{err[-600:]}")
        return False
    except subprocess.TimeoutExpired:
        print("[XAI] ffmpeg timed out.")
        return False
    except Exception as e:
        print(f"[XAI] ffmpeg exception: {e}")
        return False