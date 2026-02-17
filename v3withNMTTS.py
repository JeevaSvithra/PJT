import cv2
import numpy as np
import pyttsx3
import time

# Function to calculate distance between two points
def calculate_distance(point1, point2):
    return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

# Function to calculate physical distance between two points    
def calculate_physical_distance(focal_length, known_width, pixel_width):
    return (known_width * focal_length) / pixel_width

# Function to prioritize objects within a given radius
def prioritize_objects(objects, reference_point, max_distance):
    prioritized_objects = []
    for obj in objects:
        obj_center = (obj[0] + obj[2] // 2, obj[1] + obj[3] // 2)
        distance = calculate_distance(reference_point, obj_center)
        if distance <= max_distance:
            prioritized_objects.append((obj, distance))
    prioritized_objects.sort(key=lambda x: x[1])  # Sort by distance
    return prioritized_objects

# Load YOLO
net = cv2.dnn.readNet("yolov3.weights","yolov3.cfg")
layer_names = net.getUnconnectedOutLayersNames()

# Load class labels
with open("coco.names", "r") as f:
    classes = f.read().strip().split("\n")

# Camera calibration parameters (adjust these based on your camera and calibration)
focal_length = 1000.0  # Focal length in pixels
known_width = 20.0  # Known width of the object in centimeters

# Open a video capture object (use 0 for default camera)
cap = cv2.VideoCapture(0)

# Initialize text-to-speech engine
engine = pyttsx3.init()

# Set up the text-to-speech rate (words per minute)
engine.setProperty('rate', 150)

# Initialize time variables for announcing every 10 seconds
start_time = time.time()
elapsed_time = 0

while True:
    ret, frame = cap.read()

    # Object detection using YOLO
    height, width = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(layer_names)

    # Parse the outputs
    objects = []
    confidences = []
    class_ids = []
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5:
                # Extract object information
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x = center_x - w // 2
                y = center_y - h // 2
                objects.append((x, y, w, h))
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # Apply non-maximum suppression
    indices = cv2.dnn.NMSBoxes(objects, confidences, score_threshold=0.5, nms_threshold=0.4)

    # Perform prioritization within a 200-pixel radius from the reference point
    reference_point = (width // 2, height // 2)  # Center of the frame
    max_distance = 200.0  # Adjust as needed

    prioritized_objects = []
    if len(indices) > 0:
        for i in indices.flatten():
            obj = objects[i]
            x, y, w, h = obj
            class_id = class_ids[i]
            label = classes[class_id]
            prioritized_objects.append((x, y, w, h, label))

    # Draw bounding boxes, object names, and distances on the frame
    for obj in prioritized_objects:
        x, y, w, h, label = obj
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Calculate physical distance in centimeters
        pixel_width = w  # Width of the object in pixels
        physical_distance = calculate_physical_distance(focal_length, known_width, pixel_width)

        # Display object name and distance
        text = f"{label}: {physical_distance:.2f} cm"
        cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Display the frame
    cv2.imshow('Object Detection and Distance Calculation', frame)

    # Announce object name and distance every 10 seconds
    elapsed_time = time.time() - start_time
    if elapsed_time >= 10:
        if len(prioritized_objects) > 0:
            obj = prioritized_objects[0]  # Get the closest object
            _, _, _, _, label = obj
            text_to_speech = f"The nearest object is {label} at approximately {physical_distance:.2f} centimeters away."
            engine.say(text_to_speech)
            engine.runAndWait()
        start_time = time.time()  # Reset the timer

    # Exit on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()
