import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model
model = load_model("plant_model.h5")

# Your class labels (same as training)
classes = ['Tomato_Early_blight', 'Tomato_Late_blight', 'Tomato_healthy']

# Load image
img = cv2.imread("test.jpg")

if img is None:
    print("❌ Image not found")
    exit()

# Preprocess
img_resized = cv2.resize(img, (128,128))
img_resized = img_resized / 255.0
img_resized = np.reshape(img_resized, (1,128,128,3))

# Predict
prediction = model.predict(img_resized)
predicted_class = classes[np.argmax(prediction)]

# Convert to Healthy / Disease
if predicted_class == 'Tomato_healthy':
    result = "Healthy"
    color = (0,255,0)   # Green
else:
    result = "Disease"
    color = (0,0,255)   # Red

# Put result on image
cv2.putText(img, result, (20,40),
            cv2.FONT_HERSHEY_SIMPLEX, 1,
            color, 2)

# Show image
cv2.imshow("Plant Result", img)

cv2.waitKey(0)
cv2.destroyAllWindows()