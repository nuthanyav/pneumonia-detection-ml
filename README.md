# 🩻 Pneumonia Detection Using Machine Learning

A Flask web application that classifies chest X-ray images as **Normal**, **Bacterial Pneumonia**, or **Viral Pneumonia** using image preprocessing combined with deep feature extraction and a Random Forest classifier.

## 🔍 How It Works

1. **Upload** a chest X-ray image through the web interface.
2. **Preprocessing** — the image is enhanced using:
   - Grayscale conversion
   - CLAHE (contrast enhancement)
   - Gaussian blur (noise reduction)
   - Canny edge detection
   - HSV blending
3. **Feature Extraction** — a pretrained **ResNet50** (ImageNet weights) extracts deep features from the processed image.
4. **Classification** — the extracted features are passed to a trained **Random Forest** model, which predicts the class.
5. **Result** — the app displays the prediction along with a relevant health precaution message.

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python, Flask |
| Deep Learning | TensorFlow / Keras (ResNet50) |
| Classical ML | scikit-learn (Random Forest) |
| Image Processing | OpenCV |
| Frontend | HTML, CSS, Bootstrap |

## 📂 Project Structure

```
pneumonia-detection-ml/
├── app.py                   # Flask app & routes
├── model_testing_code.py    # Preprocessing + feature extraction + prediction pipeline
├── random_forest_model.pkl  # Trained classifier
├── requirements.txt
├── Procfile                 # For deployment (e.g. Heroku)
├── static/
│   ├── css/
│   ├── images/
│   └── scripts/
└── templates/
    ├── layout.html
    ├── index.html
    ├── disease.html
    └── disease-result.html
```

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/nuthanyav/pneumonia-detection-ml.git
cd pneumonia-detection-ml

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the app
python app.py
```

The app will be available at `http://127.0.0.1:5000/`.

## 📸 Usage

1. Open the home page.
2. Navigate to the **Verification** page.
3. Upload a chest X-ray image.
4. View the predicted classification and accompanying guidance.

## ⚠️ Disclaimer

This project is built for educational and demonstration purposes only. It is **not a substitute for professional medical diagnosis**. Always consult a qualified healthcare provider for medical concerns.

## 👤 Author

**Nuthanya V**
- GitHub: [@nuthanyav](https://github.com/nuthanyav)
- LinkedIn: [nuthanyav](https://www.linkedin.com/in/nuthanyav)
- Portfolio: [nuthanya-v-portfolio.lovable.app](https://nuthanya-v-portfolio.lovable.app)
