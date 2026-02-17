import cv2
import numpy as np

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

# Load YOLOv7
net = cv2.dnn.readNet("yolov3.weights","yolov3.cfg")
layer_names = net.getUnconnectedOutLayersNames()

# Camera calibration parameters (adjust these based on your camera and calibration)
focal_length = 1000.0  # Focal length in pixels
known_width = 20.0  # Known width of the object in centimeters

# Open a video capture object (use 0 for default camera)
cap = cv2.VideoCapture(0)

# Mapping class IDs to object names for YOLOv7 Tiny
class_names = {
    0: 'Person',
    1: 'Bicycle',
    2: 'Car',
    3: 'Motorcycle',
    4: 'Airplane',
    5: 'Bus',
    6: 'Train',
    7: 'Truck',
    8: 'Boat',
    9: 'Traffic Light',
    10: 'Fire Hydrant',
    11: 'Stop Sign',
    12: 'Parking Meter',
    13: 'Bench',
    14: 'Bird',
    15: 'Cat',
    16: 'Dog',
    17: 'Horse',
    18: 'Sheep',
    19: 'Cow',
    20: 'Elephant',
    21: 'Bear',
    22: 'Zebra',
    23: 'Giraffe',
    24: 'Backpack',
    25: 'Umbrella',
    26: 'Handbag',
    27: 'Tie',
    28: 'Suitcase',
    29: 'Frisbee',
    30: 'Skis',
    31: 'Snowboard',
    32: 'Sports Ball',
    33: 'Kite',
    34: 'Baseball Bat',
    35: 'Baseball Glove',
    36: 'Skateboard',
    37: 'Surfboard',
    38: 'Tennis Racket',
    39: 'Bottle',
    40: 'Wine Glass',
    41: 'Cup',
    42: 'Fork',
    43: 'Knife',
    44: 'Spoon',
    45: 'Bowl',
    46: 'Banana',
    47: 'Apple',
    48: 'Sandwich',
    49: 'Orange',
    50: 'Mobile Phone',
    # Add more class mappings as needed
}


while True:
    ret, frame = cap.read()

    # Object detection using YOLOv7
    height, width = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(layer_names)

    # Parse the outputs
    objects = []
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
                objects.append((x, y, w, h, class_id))

    # Perform prioritization within a 200-pixel radius from the reference point
    reference_point = (width // 2, height // 2)  # Center of the frame
    max_distance = 200.0  # Adjust as needed

    prioritized_objects = prioritize_objects(objects, reference_point, max_distance)

    # Display the frame with bounding boxes and distances
    frame_objects = []  # To store detected objects and distances for the current frame
    for obj, distance in prioritized_objects:
        x, y, w, h, class_id = obj
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Calculate physical distance in centimeters
        pixel_width = w  # Width of the object in pixels
        physical_distance = calculate_physical_distance(focal_length, known_width, pixel_width)

        # Map class ID to object name
        object_name = class_names.get(class_id, f'Class {class_id}')

        cv2.putText(frame, f"{object_name}: {physical_distance:.2f} cm", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Store detected object and distance for the current frame
        frame_objects.append((object_name, physical_distance))

    # Display the frame
    cv2.imshow('Object Detection and Distance Calculation', frame)

    # Print detected objects and distances for the current frame
    if frame_objects:
        print("Detected objects and distances:")
        for object_name, distance in frame_objects:
            print(f"{object_name}: {distance:.2f} cm")

    # Exit on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()
