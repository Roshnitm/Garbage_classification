import cv2
import numpy as np
from utils.predict import predict_from_array

# -----------------------------
# Parameters
# -----------------------------
min_contour_area = 2000  # minimum contour area to be considered an object
blur_kernel = (5, 5)     # Gaussian blur kernel
threshold_value = 120     # threshold value for binary conversion

# -----------------------------
# Start webcam
# -----------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # -----------------------------
    # Preprocess frame for object detection
    # -----------------------------
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, blur_kernel, 0)
    _, thresh = cv2.threshold(blur, threshold_value, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # -----------------------------
    # Process each contour
    # -----------------------------
    for cnt in contours:
        if cv2.contourArea(cnt) < min_contour_area:
            continue  # Skip small noise

        x, y, w, h = cv2.boundingRect(cnt)
        crop = frame[y:y+h, x:x+w]

        # Predict class using MobileNet
        predicted_class, confidence = predict_from_array(crop)

        # Draw bounding box
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"{predicted_class} {confidence}%",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    # Show live frame
    cv2.imshow("Waste Classifier", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
