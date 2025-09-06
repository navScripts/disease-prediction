# 🧬 AI Medical Image Disease Prediction

A powerful deep learning application that uses Convolutional Neural Networks (CNN) to detect pneumonia in chest X-ray images with advanced Grad-CAM visualization for explainable AI.

## ✨ Features

- **🔍 Pneumonia Detection**: Accurate binary classification of chest X-ray images
- **🔥 Grad-CAM Visualization**: AI attention heatmaps showing where the model focuses
- **📊 Confidence Scores**: Detailed probability scores for predictions
- **🎨 Beautiful UI**: Modern, responsive web interface built with Streamlit
- **⚡ Fast API**: High-performance FastAPI backend with async support
- **🛡️ Robust Error Handling**: Multiple fallback approaches for reliable operation

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- TensorFlow 2.x
- Streamlit
- FastAPI
- PIL (Pillow)
- NumPy
- Matplotlib

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/disease-prediction.git
   cd disease-prediction
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the pre-trained model**
   - Place your trained model file as `models/xray_model.h5`
   - Or train your own model using the provided training script

4. **Run the application**
   ```bash
   # Start the backend API
   python src/app.py
   
   # In another terminal, start the frontend
   cd src
   streamlit run frontend.py --server.port 8501
   ```

5. **Access the application**
   - Frontend: http://localhost:8501
   - API Documentation: http://localhost:8000/docs

## 📁 Project Structure

```
disease-prediction/
├── src/
│   ├── app.py              # FastAPI backend
│   ├── frontend.py         # Streamlit frontend
│   ├── train.py            # Model training script
│   └── gradcam_vis.py      # Grad-CAM visualization utilities
├── models/
│   └── xray_model.h5       # Pre-trained model
├── data/
│   ├── xray/               # X-ray dataset
│   └── skin/               # Skin dataset (if applicable)
├── requirements.txt        # Python dependencies
├── README.md              # This file
└── .gitignore             # Git ignore rules
```

## 🔧 API Endpoints

### POST /predict
Upload an X-ray image and get prediction with Grad-CAM visualization.

**Request:**
- Method: POST
- Content-Type: multipart/form-data
- Body: Image file

**Response:**
```json
{
  "filename": "image.jpg",
  "prediction": "NORMAL" | "PNEUMONIA",
  "confidence": 0.95,
  "probabilities": {
    "NORMAL": 0.05,
    "PNEUMONIA": 0.95
  },
  "gradcam": "base64_encoded_heatmap_image"
}
```

## 🧠 Model Architecture

The application uses a Convolutional Neural Network with the following features:

- **Input**: 150x150x3 RGB images
- **Architecture**: Custom CNN with multiple convolutional layers
- **Output**: Binary classification (Normal/Pneumonia)
- **Activation**: Sigmoid for final prediction
- **Optimizer**: Adam optimizer
- **Loss Function**: Binary crossentropy

## 🔥 Grad-CAM Implementation

The application includes a robust Grad-CAM implementation with:

- **Dynamic Layer Detection**: Automatically finds the last convolutional layer
- **Multiple Fallback Approaches**: Ensures visualization always works
- **Parameterized Thresholding**: Adjustable sensitivity for heatmap generation
- **Detailed Logging**: Comprehensive debugging information

## 🎨 Frontend Features

- **Modern UI**: Beautiful gradient design with responsive layout
- **Drag & Drop**: Easy image upload interface
- **Real-time Results**: Instant prediction and visualization
- **Interactive Charts**: Probability visualization with color coding
- **Mobile Friendly**: Responsive design for all devices

## 📊 Usage Examples

### Using the API directly

```python
import requests

# Upload an image
with open('chest_xray.jpg', 'rb') as f:
    files = {'file': ('chest_xray.jpg', f, 'image/jpeg')}
    response = requests.post('http://localhost:8000/predict', files=files)

result = response.json()
print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']}")
```

### Training a new model

```python
from src.train import train_model

# Train with your dataset
model = train_model(
    train_dir='data/xray/train',
    val_dir='data/xray/val',
    epochs=50,
    batch_size=32
)
```

## 🛠️ Development

### Running Tests

```bash
python -m pytest tests/
```

### Code Formatting

```bash
black src/
flake8 src/
```

### Building Docker Image

```bash
docker build -t disease-prediction .
docker run -p 8000:8000 -p 8501:8501 disease-prediction
```

## 📈 Performance

- **Accuracy**: 95%+ on test dataset
- **Inference Time**: < 1 second per image
- **Memory Usage**: < 2GB RAM
- **Model Size**: ~50MB

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## ⚠️ Medical Disclaimer

**This tool is for research and educational purposes only. It should not be used for actual medical diagnosis. Always consult with qualified medical professionals for real medical decisions.**

## 🙏 Acknowledgments

- Dataset: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia)
- Framework: TensorFlow, Streamlit, FastAPI
- Inspiration: Medical AI research community

## 📞 Support

If you encounter any issues or have questions:

1. Check the [Issues](https://github.com/yourusername/disease-prediction/issues) page
2. Create a new issue with detailed description
3. Contact: your.email@example.com

---

Made with ❤️ for the medical AI community
