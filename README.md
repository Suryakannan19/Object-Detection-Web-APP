# 🔍 VisionAI — Real-Time Object Detection Web App

![Python](https://img.shields.io/badge/Python-3.9+-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red?style=flat-square&logo=streamlit)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

A sleek, production-grade object detection web app powered by **YOLOv8** and **Streamlit**. Upload images or videos and detect 80 object classes in real time with confidence scoring, analytics charts, and downloadable results.

---

## ✨ Features

- 🖼️ **Image Detection** — Upload JPG/PNG/WEBP images, get annotated results instantly
- 🎬 **Video Detection** — Process full videos with frame-by-frame detection and live preview
- 📊 **Detection Analytics** — Interactive bar charts showing object frequency per class
- ⚙️ **Adjustable Parameters** — Tune confidence & IoU thresholds in real time
- 🏎️ **Model Selection** — Choose between YOLOv8 nano/small/medium based on speed vs accuracy needs
- ⬇️ **Download Results** — Export annotated images and processed videos

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/visionai-object-detection.git
cd visionai-object-detection
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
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

## 🎯 Detectable Object Classes (80 COCO classes)

`person` `bicycle` `car` `motorcycle` `airplane` `bus` `train` `truck` `boat` `traffic light` `fire hydrant` `stop sign` `parking meter` `bench` `bird` `cat` `dog` `horse` `sheep` `cow` `elephant` `bear` `zebra` `giraffe` `backpack` `umbrella` `handbag` `tie` `suitcase` `frisbee` `skis` `snowboard` `sports ball` `kite` `baseball bat` `baseball glove` `skateboard` `surfboard` `tennis racket` `bottle` `wine glass` `cup` `fork` `knife` `spoon` `bowl` `banana` `apple` `sandwich` `orange` `broccoli` `carrot` `hot dog` `pizza` `donut` `cake` `chair` `couch` `potted plant` `bed` `dining table` `toilet` `tv` `laptop` `mouse` `remote` `keyboard` `cell phone` `microwave` `oven` `toaster` `sink` `refrigerator` `book` `clock` `vase` `scissors` `teddy bear` `hair drier` `toothbrush`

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

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
