# Deepfake Video Detection with CViT

Deepfake video detection system built for a final-year major project. The application uses a hybrid CNN + Vision Transformer model (CViT2) to classify uploaded videos as `REAL` or `FAKE`, with Grad-CAM visual explanations for frame-level inspection.

## Features

- FastAPI backend for video upload, inference, and XAI video streaming
- Streamlit frontend for interactive upload, preview, results, and session stats
- CViT2-based face-swap deepfake detection pipeline
- Frame confidence chart and frame-by-frame gallery
- Optional Grad-CAM heatmap video generation

## Project Structure

```text
.
|-- backend/
|   `-- app.py                 # FastAPI inference API
|-- frontend/
|   `-- streamlit_app.py       # Streamlit UI
|-- cvit/                      # CViT model code, helpers, weights, XAI
|-- .gitignore
`-- README.md
```

## Tech Stack

- Python
- FastAPI
- Streamlit
- PyTorch
- OpenCV
- facenet-pytorch
- torchvision
- pandas
- requests
- decord
- einops
- albumentations

## How It Works

1. A user uploads a video in the Streamlit UI.
2. The frontend sends the file to the FastAPI `/predict` endpoint.
3. The backend samples frames, extracts faces, and runs CViT2 inference.
4. The app returns the final label, confidence, and frame-level scores.
5. If enabled, the backend also generates a Grad-CAM heatmap video and serves it through `/xai-video/{job_id}`.

## Local Setup

### 1. Create and activate a virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies

Install the packages required by the backend, frontend, and model code:

```powershell
pip install fastapi uvicorn streamlit requests pandas opencv-python torch torchvision facenet-pytorch decord einops albumentations tqdm pillow
```

Depending on your environment, you may also need compatible PyTorch wheels for your CPU or GPU setup.

### 3. Ensure model assets are available

The inference code expects local model assets inside `cvit/`, including files such as:

- `cvit/weight/cvit2_deepfake_detection_ep_50.pth`
- `cvit/helpers/blazeface.pth`
- `cvit/helpers/anchors.npy`

Large model files are excluded from Git by default, so keep them locally or distribute them separately.

## Running the Application

### Start the backend

```powershell
uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```

### Start the frontend

In a second terminal:

```powershell
streamlit run frontend/streamlit_app.py
```

The frontend is configured to call the backend at `http://127.0.0.1:8000`.

## API Endpoints

- `GET /health` - health check
- `POST /predict` - upload a video and run inference
- `GET /xai-video/{job_id}` - stream the generated Grad-CAM video

## Notes for GitHub Publishing

- This repo is configured to ignore `.env` files, Streamlit secrets, logs, uploaded videos, generated result files, datasets, and large model checkpoints.
- No environment-variable based secrets are currently referenced in the Python code.
- Review `git status` before pushing so only intended source files are included.

## Recommended Before Push

- Add screenshots or a demo GIF to improve the repository presentation
- Add a `requirements.txt` if you want one-command dependency setup
- Decide whether `cvit/` should remain a separate Git repository or be merged into this main repository

## License

Add the license that matches how you want to share the project.
