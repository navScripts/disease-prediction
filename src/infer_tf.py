import argparse, numpy as np
from PIL import Image
import tensorflow as tf

IMG_SIZE = (150, 150)                  # must match training
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]  # binary sigmoid: prob>0.5 => PNEUMONIA

def load_model(model_path: str):
    return tf.keras.models.load_model(model_path)

def preprocess_image(path: str):
    img = Image.open(path).convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)  # (1, 150, 150, 3)
    return arr

def predict(model, image_path: str):
    x = preprocess_image(image_path)
    prob_pneu = float(model.predict(x, verbose=0)[0][0])   # sigmoid
    label = CLASS_NAMES[1] if prob_pneu >= 0.5 else CLASS_NAMES[0]
    conf = prob_pneu if label == "PNEUMONIA" else 1.0 - prob_pneu
    return label, conf

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--image", required=True, help="path to input image")
    ap.add_argument("-m", "--model", default="../models/xray_model.h5")
    args = ap.parse_args()

    model = load_model(args.model)
    label, conf = predict(model, args.image)
    print(f"Prediction: {label} (confidence: {conf*100:.2f}%)")
