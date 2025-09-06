from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse # <-- Added JSONResponse here for clarity
import numpy as np
from PIL import Image
import tensorflow as tf
import io, base64
import matplotlib.cm as cm
import os

# -------------------------
# App initialization
# -------------------------
app = FastAPI(title="X-ray Pneumonia Classifier with Grad-CAM")

# Model and constants
IMG_SIZE = (150, 150)
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
CONFIDENCE_THRESHOLD = 0.75  # <-- You can adjust this value (e.g., 0.75 means 75% confidence)

# Find model path - try different locations
def find_model_path():
    possible_paths = [
        "models/xray_model.h5",
        "../models/xray_model.h5",
        os.path.join(os.path.dirname(__file__), "..", "models", "xray_model.h5")
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            return path
    
    raise FileNotFoundError(f"Model file not found. Tried paths: {possible_paths}")

MODEL_PATH = find_model_path()

# Load model once
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"Model loaded successfully from: {MODEL_PATH}")
except Exception as e:
    print(f"Error loading model: {e}")
    raise

# Warm up the model so outputs are defined
print("Warming up model...")
dummy_input = np.zeros((1, 150, 150, 3), dtype=np.float32)
try:
    _ = model(dummy_input)
    print("Model warm-up successful - outputs are now defined")
except Exception as e:
    print(f"Model warm-up failed: {e}")
    # Try alternative warm-up approach
    try:
        _ = model.predict(dummy_input, verbose=0)
        print("Alternative warm-up successful")
    except Exception as e2:
        print(f"Alternative warm-up also failed: {e2}")
        raise


# -------------------------
# Preprocessing and Grad-CAM (No changes needed in these functions)
# -------------------------

def preprocess_image_bytes(bytes_data: bytes):
    img = Image.open(io.BytesIO(bytes_data)).convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0), img

def make_gradcam_heatmap(img_array, model, last_conv_layer_name=None, pred_index=None, threshold_percentile=70):
    try:
        # Dynamically find the last convolutional layer if not provided
        if last_conv_layer_name is None:
            conv_layers = [layer for layer in model.layers if 'conv' in layer.name.lower()]
            if not conv_layers:
                raise ValueError("No convolutional layers found in the model")
            last_conv_layer = conv_layers[-1]
            print(f"Auto-detected last conv layer: {last_conv_layer.name}")
        else:
            try:
                last_conv_layer = model.get_layer(last_conv_layer_name)
                print(f"Using specified layer: {last_conv_layer.name}")
            except ValueError:
                print(f"Layer '{last_conv_layer_name}' not found, auto-detecting...")
                conv_layers = [layer for layer in model.layers if 'conv' in layer.name.lower()]
                if not conv_layers:
                    raise ValueError("No convolutional layers found in the model")
                last_conv_layer = conv_layers[-1]
                print(f"Auto-detected last conv layer: {last_conv_layer.name}")
        
        # Ensure model is warmed up before creating gradient model
        print("Ensuring model is warmed up...")
        dummy_input = np.zeros((1, 150, 150, 3), dtype=np.float32)
        _ = model(dummy_input)
        
        # Create gradient model with error handling
        try:
            grad_model = tf.keras.models.Model(
                [model.inputs], 
                [last_conv_layer.output, model.outputs[0]]
            )
        except Exception as e:
            print(f"Error creating gradient model: {e}")
            # Try alternative approach - use model.predict first
            print("Trying alternative gradient model creation...")
            _ = model.predict(img_array, verbose=0)
            grad_model = tf.keras.models.Model(
                [model.inputs], 
                [last_conv_layer.output, model.outputs[0]]
            )

        with tf.GradientTape() as tape:
            # Watch the input tensor
            tape.watch(img_array)
            conv_outputs, predictions = grad_model(img_array)
            if pred_index is None:
                pred_index = tf.argmax(predictions[0])
            class_channel = predictions[:, pred_index]

        # Compute gradients with respect to conv_outputs
        grads = tape.gradient(class_channel, conv_outputs)
        if grads is None:
            print("Warning: Could not compute gradients, trying alternative approach...")
            # Alternative approach: compute gradients with respect to the input
            with tf.GradientTape() as tape2:
                tape2.watch(img_array)
                predictions = model(img_array)
                if pred_index is None:
                    pred_index = tf.argmax(predictions[0])
                class_channel = predictions[:, pred_index]
            
            grads = tape2.gradient(class_channel, img_array)
            if grads is None:
                raise ValueError("Could not compute gradients with either approach")
            else:
                print("Using alternative gradient computation approach")
                # For input gradients, we need to reshape and use different pooling
                grads = tf.reduce_mean(grads, axis=(0, 1, 2))
                # Create a simple heatmap from input gradients
                heatmap = tf.reduce_sum(tf.abs(grads), axis=-1)
                heatmap = tf.maximum(heatmap, 0)
                heatmap_max = tf.reduce_max(heatmap)
                if heatmap_max > 0:
                    heatmap = heatmap / heatmap_max
                
                # Convert to numpy and apply thresholding
                heatmap_np = heatmap.numpy()
                print(f"Alternative approach - Shape: {heatmap_np.shape}, Min: {np.min(heatmap_np):.6f}, Max: {np.max(heatmap_np):.6f}")
                
                # Apply thresholding
                threshold = np.percentile(heatmap_np, threshold_percentile)
                heatmap_np = np.where(heatmap_np >= threshold, heatmap_np, 0)
                
                if np.max(heatmap_np) > 0:
                    heatmap_np = heatmap_np / np.max(heatmap_np)
                
                return heatmap_np
        
        # Global average pooling of gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        # Weight the feature maps by the gradients
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        # Normalize the heatmap to 0-1 range
        heatmap = tf.maximum(heatmap, 0)
        heatmap_max = tf.reduce_max(heatmap)
        if heatmap_max > 0:
            heatmap = heatmap / heatmap_max
        
        # Convert to numpy and log BEFORE thresholding
        heatmap_np = heatmap.numpy()
        print(f"BEFORE thresholding - Shape: {heatmap_np.shape}, Min: {np.min(heatmap_np):.6f}, Max: {np.max(heatmap_np):.6f}, Non-zero: {np.count_nonzero(heatmap_np)}")
        
        # Apply soft thresholding with parameterized percentile
        threshold = np.percentile(heatmap_np, threshold_percentile)
        print(f"Applying threshold: {threshold:.6f} (percentile {threshold_percentile})")
        heatmap_np = np.where(heatmap_np >= threshold, heatmap_np, 0)
        
        # Log AFTER thresholding
        print(f"AFTER thresholding - Min: {np.min(heatmap_np):.6f}, Max: {np.max(heatmap_np):.6f}, Non-zero: {np.count_nonzero(heatmap_np)}")
        
        # Re-normalize after thresholding to ensure 0-1 range (max=1)
        if np.max(heatmap_np) > 0:
            heatmap_np = heatmap_np / np.max(heatmap_np)
            print(f"FINAL heatmap - Min: {np.min(heatmap_np):.6f}, Max: {np.max(heatmap_np):.6f}, Non-zero: {np.count_nonzero(heatmap_np)}")
        else:
            print("WARNING: All activations filtered out by threshold!")
        
        return heatmap_np
        
    except Exception as e:
        print(f"Grad-CAM error: {e}")
        print("Attempting fallback: using simple activation-based heatmap...")
        
        try:
            # Fallback: create a simple heatmap based on the last conv layer activations
            if last_conv_layer_name is None:
                conv_layers = [layer for layer in model.layers if 'conv' in layer.name.lower()]
                if not conv_layers:
                    raise ValueError("No convolutional layers found")
                last_conv_layer = conv_layers[-1]
            else:
                last_conv_layer = model.get_layer(last_conv_layer_name)
            
            # Create a model that outputs the last conv layer
            conv_model = tf.keras.models.Model([model.inputs], [last_conv_layer.output])
            conv_outputs = conv_model(img_array)
            
            # Create heatmap by averaging across channels
            heatmap = tf.reduce_mean(conv_outputs, axis=-1)
            heatmap = tf.squeeze(heatmap)
            heatmap = tf.maximum(heatmap, 0)
            
            # Normalize
            heatmap_max = tf.reduce_max(heatmap)
            if heatmap_max > 0:
                heatmap = heatmap / heatmap_max
            
            # Convert to numpy and apply thresholding
            heatmap_np = heatmap.numpy()
            threshold = np.percentile(heatmap_np, threshold_percentile)
            heatmap_np = np.where(heatmap_np >= threshold, heatmap_np, 0)
            
            if np.max(heatmap_np) > 0:
                heatmap_np = heatmap_np / np.max(heatmap_np)
            
            print(f"Fallback heatmap created - Shape: {heatmap_np.shape}, Non-zero: {np.count_nonzero(heatmap_np)}")
            return heatmap_np
            
        except Exception as fallback_error:
            print(f"Fallback also failed: {fallback_error}")
            # Return empty heatmap as final fallback
            return np.zeros((img_array.shape[1], img_array.shape[2]))


def overlay_heatmap(heatmap, original_img, alpha=0.4):
    # This entire function remains the same
    try:
        heatmap_resized = np.array(Image.fromarray(heatmap).resize(original_img.size))
        if np.max(heatmap_resized) == 0:
            return original_img
        
        jet = cm.get_cmap("jet")
        jet_colors = jet(np.arange(256))[:, :3]
        jet_heatmap = np.uint8(jet_colors[np.uint8(heatmap_resized * 255)] * 255)
        
        jet_heatmap_pil = Image.fromarray(jet_heatmap)
        
        # Create a mask for blending
        mask = Image.fromarray(np.uint8(heatmap_resized * 255 * alpha), 'L')
        
        # Blend images
        blended_img = Image.composite(jet_heatmap_pil, original_img, mask)
        
        return blended_img
    except Exception as e:
        print(f"Overlay error: {e}")
        return original_img

# -------------------------
# Routes
# -------------------------
@app.get("/", response_class=HTMLResponse)
def form():
    return """
    <h2>X-ray Pneumonia Classifier with Grad-CAM</h2>
    <form action="/predict" method="post" enctype="multipart/form-data">
        <input name="file" type="file" accept="image/*"/>
        <button type="submit">Predict</button>
    </form>
    """

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    x, original_img = preprocess_image_bytes(data)

    # Prediction
    prob_pneu = float(model.predict(x, verbose=0)[0][0])
    label = CLASS_NAMES[1] if prob_pneu >= 0.5 else CLASS_NAMES[0]
    confidence = prob_pneu if label == "PNEUMONIA" else 1.0 - prob_pneu

    # --- NEW LOGIC: CONFIDENCE THRESHOLD CHECK ---
    if confidence < CONFIDENCE_THRESHOLD:
        # If confidence is too low, reject the image with a 400 Bad Request error
        return JSONResponse(
            status_code=400,
            content={"error": f"Low confidence score ({confidence*100:.1f}%). Please upload a clear, valid X-ray image."}
        )
    # --- END OF NEW LOGIC ---

    # Grad-CAM Heatmap (runs only if confidence is high enough)
    heatmap = make_gradcam_heatmap(x, model)
    overlayed_img = overlay_heatmap(heatmap, original_img, alpha=0.35)

    # Convert to base64
    buffered = io.BytesIO()
    overlayed_img.convert('RGB').save(buffered, format="PNG")
    heatmap_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

    return {
        "filename": file.filename,
        "prediction": label,
        "confidence": round(confidence, 4),
        "probabilities": {
            "NORMAL": round(1.0 - prob_pneu, 4),
            "PNEUMONIA": round(prob_pneu, 4)
        },
        "gradcam": heatmap_base64
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)