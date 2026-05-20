"""
cvit_prediction.py
------------------
Stdout contract:
    Prediction: <confidence> <REAL|FAKE>
    Frame-Confidences: 0.82,0.91,...   (always 10 values)
    AI-Detection: <confidence> <Realism|Deepfake>
    AI-Votes: <fake> fake / <real> real
    AI-Frame-Confidences: 0.82,0.91,...
    --- <elapsed> seconds ---
"""

import os
import argparse
import torch
from time import perf_counter

from model.pred_func import load_cvit, df_face

FAKE_THRESHOLD = 0.75
MAJORITY_RATIO = 0.60


def _find_video(job_dir: str):
    VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mpeg"}
    for fname in os.listdir(job_dir):
        if os.path.splitext(fname)[1].lower() in VIDEO_EXTS:
            return os.path.join(job_dir, fname)
    return None


def _run_cvit_prediction(model, video_path: str, num_frames: int):
    """Overall CViT2 prediction using df_face pipeline."""
    df = df_face(video_path, num_frames)

    if not isinstance(df, torch.Tensor) or df.shape[0] == 0:
        print("[WARN] No faces extracted from video.")
        return None, None, []

    with torch.no_grad():
        logits = model(df.float())
        probs = torch.softmax(logits, dim=1)
        mean_probs = probs.mean(dim=0)

    fake_mean = float(mean_probs[1].item())
    real_mean = float(mean_probs[0].item())
    frame_confidences = [round(float(x), 4) for x in probs[:, 1].detach().cpu().tolist()]
    valid_confidences = frame_confidences[:]

    fake_votes = sum(1 for c in valid_confidences if c >= FAKE_THRESHOLD)
    fake_ratio = fake_votes / len(valid_confidences)
    avg_fake_conf = sum(valid_confidences) / len(valid_confidences)

    print(
        f"[CViT2] logits_shape={tuple(logits.shape)} "
        f"mean_real={real_mean:.4f} mean_fake={fake_mean:.4f} "
        f"fake_votes={fake_votes}/{len(valid_confidences)} "
        f"threshold={FAKE_THRESHOLD:.2f} ratio={fake_ratio:.2f}"
    )

    if fake_ratio >= MAJORITY_RATIO:
        label = "FAKE"
        confidence = max(avg_fake_conf, fake_ratio)
    else:
        label = "REAL"
        confidence = max(1.0 - avg_fake_conf, 1.0 - fake_ratio, real_mean)

    while len(frame_confidences) < num_frames:
        frame_confidences.append(0.0)

    return label, float(confidence), frame_confidences


def _run_xai(model, video_path: str, num_frames: int):
    from xai.cvit_xai import generate_fullframe_xai_video
    output_path = os.path.join(os.path.dirname(video_path), "xai_video.mp4")
    try:
        generate_fullframe_xai_video(model, video_path, output_path, num_frames)
    except Exception as e:
        print(f"[ERROR] CViT2 XAI failed: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p", type=str, required=True)
    parser.add_argument("--f", type=int, default=10)
    parser.add_argument("--n", type=str, default="cvit2")
    parser.add_argument("--explain", action="store_true")
    args = parser.parse_args()

    print(f"\nUsing Model : {args.n}")
    print(f"Job Dir     : {args.p}")
    print(f"Frames      : {args.f}")
    print(f"XAI         : {args.explain}\n")

    model = load_cvit("cvit2_deepfake_detection_ep_50.pth", args.n, False)
    model.eval()

    video_path = _find_video(args.p)
    if video_path is None:
        print("[ERROR] No video file found.")
        return

    print(f"Processing  : {os.path.basename(video_path)}")
    start = perf_counter()

    label, confidence, frame_confidences = _run_cvit_prediction(model, video_path, args.f)

    elapsed = perf_counter() - start

    if label is None:
        print("[ERROR] Prediction failed - no faces detected.")
        print(f"\n--- {elapsed:.3f} seconds ---")
        return

    if args.explain:
        print("Generating CViT2 Grad-CAM heatmap video...")
        _run_xai(model, video_path, args.f)

    print(f"\nPrediction: {confidence:.4f} {label}")

    if frame_confidences:
        print(f"Frame-Confidences: {','.join(str(c) for c in frame_confidences)}")

    print(f"\n--- {elapsed:.3f} seconds ---")


if __name__ == "__main__":
    main()
