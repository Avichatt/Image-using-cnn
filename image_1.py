import tensorflow as tf
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from skimage import io, transform
import numpy as np
import matplotlib.pyplot as plt

# Load VGG16 model without top classification layers
model = VGG16(weights='imagenet', include_top=False)

# Load and resize image (Mountain)
# Using a public image URL
img_url = "https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?q=80&w=1000&auto=format&fit=crop"
raw_img = io.imread(img_url)
img = transform.resize(raw_img, (224, 224))  # resize to VGG16 input size

# Prepare image for VGG16
x = np.expand_dims(img, axis=0)        # add batch dimension
if x.shape[-1] == 4:
  x = x[:, :, :, :3]
x = preprocess_input(x.astype(np.float32))  # preprocess for VGG16

# Extract features from block3_conv1
mid_layer_model = tf.keras.Model(inputs=model.input,
                                 outputs=model.get_layer('block3_conv1').output)
mid_features = mid_layer_model.predict(x)

# Visualize two channels from block3_conv1
fig, ax = plt.subplots(1, 2, figsize=(12, 6))

im0 = ax[0].imshow(mid_features[0, :, :, 0], cmap='magma')
ax[0].set_title('Block 3 Conv1 - Channel 0 (Mountain)')
plt.colorbar(im0, ax=ax[0], fraction=0.046, pad=0.04)

im1 = ax[1].imshow(mid_features[0, :, :, 1], cmap='magma')
ax[1].set_title('Block 3 Conv1 - Channel 1')
plt.colorbar(im1, ax=ax[1], fraction=0.046, pad=0.04)

plt.tight_layout()
plt.show()
