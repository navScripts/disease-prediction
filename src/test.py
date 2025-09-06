import tensorflow as tf

# Load your model
model = tf.keras.models.load_model("../models/xray_model.h5")

# Print model summary
model.summary()

# Print all layer names
for i, layer in enumerate(model.layers):
    print(i, layer.name, layer.__class__.__name__)
