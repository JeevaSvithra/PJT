import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
import cv2

# Initialize the Faster R-CNN model
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
model.eval()

# Define preprocessing transformations
preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Function to calculate distance between two points
def calculate_distance(point1, point2):
    return np.sqrt((point1[0] - point2[0])*2 + (point1[1] - point2[1])*2)

# Function to calculate physical distance between two points    
def calculate_physical_distance(focal_length, known_width, pixel_width):
    return (known_width * focal_length) / pixel_width

# Function to prioritize objects within a given radius
def prioritize_objects(objects, reference_point, max_distance):
    prioritized_objects = []
    for obj in objects:
        obj_center = ((obj[0][0] + obj[0][2]) // 2, (obj[0][1] + obj[0][3]) // 2)
        distance = calculate_distance(reference_point, obj_center)
        if distance <= max_distance:
            prioritized_objects.append((obj, distance))
    prioritized_objects.sort(key=lambda x: x[1])  # Sort by distance
    return prioritized_objects

# Camera calibration parameters (adjust these based on your camera and calibration)
focal_length = 1000.0  # Focal length in pixels
known_width = 20.0  # Known width of the object in centimeters

# Open a video capture object (use 0 for default camera)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    # Perform preprocessing
    input_tensor = preprocess(frame)
    input_batch = input_tensor.unsqueeze(0)  # Add batch dimension

    # Object detection using Faster R-CNN
    with torch.no_grad():
        output = model(input_batch)

    # Process detection results
    detections = output[0]['boxes'].cpu().numpy()
    scores = output[0]['scores'].cpu().numpy()
    objects = [((int(box[0]), int(box[1]), int(box[2]), int(box[3])), 'class') for box in detections]

    # Perform prioritization within a 200-pixel radius from the reference point
    reference_point = (frame.shape[1] // 2, frame.shape[0] // 2)  # Center of the frame
    max_distance = 200.0  # Adjust as needed

    prioritized_objects = prioritize_objects(objects, reference_point, max_distance)

    # Draw bounding boxes and distances on the frame
    for obj, distance in prioritized_objects:
        bbox, obj_class = obj
        x1, y1, x2, y2 = bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Calculate physical distance in centimeters
        pixel_width = x2 - x1  # Width of the object in pixels
        physical_distance = calculate_physical_distance(focal_length, known_width, pixel_width)

        cv2.putText(frame, f"{physical_distance:.2f} cm", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Display the frame
    cv2.imshow('Object Detection and Distance Calculation', frame)

    # Exit on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()