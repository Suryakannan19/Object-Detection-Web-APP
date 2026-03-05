# 🔍 VisionAI — Real-Time Object Detection Web App


## ✨ Features

- 🖼️ **Image Detection** — Upload JPG/PNG/WEBP images, get annotated results instantly
- 🎬 **Video Detection** — Process full videos with frame-by-frame detection and live preview
- 📊 **Detection Analytics** — Interactive bar charts showing object frequency per class
- ⚙️ **Adjustable Parameters** — Tune confidence & IoU thresholds in real time
- 🏎️ **Model Selection** — Choose between YOLOv8 nano/small/medium based on speed vs accuracy needs
- ⬇️ **Download Results** — Export annotated images and processed videos

---

## 🚀 Quick Start

###  Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

###  Install dependencies
```bash
pip install -r requirements.txt
```

###  Run the app
```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🗂️ Project Structure

```
visionai-object-detection/
│
├── app.py               # Main Streamlit application
├── requirements.txt     # Python dependencies
├── README.md            # Project documentation
└── assets/              # (Optional) Sample images for testing
```

---

## 🧠 Models Available

| Model | Parameters | Speed | Best For |
|-------|-----------|-------|----------|
| YOLOv8n | ~3.2M | ⚡ Fastest | Real-time / edge devices |
| YOLOv8s | ~11.2M | 🔄 Balanced | General use |
| YOLOv8m | ~25.9M | 🎯 Accurate | High-precision tasks |

Models are auto-downloaded from Ultralytics on first run.

---



## 🛠️ Tech Stack

- **[YOLOv8](https://github.com/ultralytics/ultralytics)** — State-of-the-art real-time object detection
- **[Streamlit](https://streamlit.io/)** — Fast Python web app framework
- **[OpenCV](https://opencv.org/)** — Image & video processing
- **[Plotly](https://plotly.com/)** — Interactive detection charts
- **[PyTorch](https://pytorch.org/)** — Deep learning backend

---

## 📈 How It Works

1. User uploads an image or video
2. YOLOv8 runs inference (forward pass through CNN backbone + detection head)
3. Non-Maximum Suppression filters overlapping boxes
4. Results are annotated and rendered with bounding boxes + confidence scores
5. Detection stats are visualized with Plotly charts


