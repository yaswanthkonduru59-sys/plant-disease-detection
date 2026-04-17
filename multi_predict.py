import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("plant_model.h5")

# Classes (same order as training)
classes = ['Tomato_Early_blight', 'Tomato_Late_blight', 'Tomato_healthy']

# Folder containing test images
folder_path = "test_images"

# Create window (important fix)
cv2.namedWindow("Result", cv2.WINDOW_NORMAL)

# Loop through images
for file in os.listdir(folder_path):

    file_path = os.path.join(folder_path, file)

    # Read image
    img = cv2.imread(file_path)

    if img is None:
        print(f"❌ Skipping {file} (not an image)")
        continue

    # Resize + preprocess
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

    # Print result in terminal
    print(f"{file} → {result}")

    # Put text on image
    cv2.putText(img, result, (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                color, 2)

    # Show image
    cv2.imshow("Result", img)

    # Wait until key press
    key = cv2.waitKey(0)

    # Press 'q' to quit early
    if key == ord('q'):
        break

# Close all windows
cv2.destroyAllWindows()