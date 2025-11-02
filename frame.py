import cv2
import os
import face_recognition
import sys
import time

# --- Settings ---
TOLERANCE = 0.45             # How strict the recognition is. Lower = stricter.
SUCCESS_THRESHOLD = 3       # Require 10 consecutive frames of success.
FAILURE_THRESHOLD = 20       # Lock out after 20 frames of an unknown person.
# ------------------

# Function to load face encodings from a specific folder
def load_face_encodings(folder_path):
    face_encodings = []
    for file in os.listdir(folder_path):
        if file.endswith('.jpg') or file.endswith('.png'):
            img_path = os.path.join(folder_path, file)
            image = face_recognition.load_image_file(img_path)
            encodings = face_recognition.face_encodings(image)
            if encodings:
                face_encodings.append(encodings[0])
    return face_encodings

# Get the user's name
user_name = input(f"Please enter your name: ").lower()

# Define the path to the user's folder
user_folder = os.path.join('images', user_name)

# Check if the folder exists
if not os.path.exists(user_folder):
    print(f"ERROR: No data found for user: {user_name}")
    print("Please run datacollect.py first to enroll your face.")
    sys.exit()

# Load the user's face encodings
print("Loading face data...")
user_face_encodings = load_face_encodings(user_folder)
print("Face data loaded. Starting camera.")

# Initialize camera
video = cv2.VideoCapture(0)

consecutive_successes = 0
consecutive_failures = 0

while True:
    ret, frame = video.read()
    if not ret:
        break

    # Find all face locations and face encodings in the *current* frame
    # This is faster than processing every frame, we only process every 5th
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    user_found = False
    
    if not face_locations:
        # No face detected, reset success counter
        consecutive_successes = 0
        cv2.putText(frame, "Looking for user...", (10, 30), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 0), 1)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        matches = face_recognition.compare_faces(user_face_encodings, face_encoding, tolerance=TOLERANCE)
        name = "Unknown"
        box_color = (0, 0, 255) # Red for Unknown

        if True in matches:
            name = user_name
            box_color = (0, 255, 0) # Green for Match
            user_found = True
        
        # Draw a box around the face
        cv2.rectangle(frame, (left, top), (right, bottom), box_color, 2)
        
        # Draw a label with the name below the face
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), box_color, cv2.FILLED)
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, name, (left + 6, bottom - 6), font, 0.5, (255, 255, 255), 1)

    # --- Passkey Logic ---
    if user_found:
        consecutive_successes += 1
        consecutive_failures = 0 # Reset failure count
        cv2.putText(frame, f"Verifying: {consecutive_successes}/{SUCCESS_THRESHOLD}", (10, 60), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 0), 1)
    else:
        consecutive_failures += 1
        consecutive_successes = 0 # Reset success count
        cv2.putText(frame, f"Warning: {consecutive_failures}/{FAILURE_THRESHOLD}", (10, 60), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 0, 255), 1)

    # Check for success
    if consecutive_successes >= SUCCESS_THRESHOLD:
        print("Access Granted!")
        # Show "ACCESS GRANTED" on the screen
        success_frame = cv2.putText(
            cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (0, 255, 0), cv2.FILLED),
            "ACCESS GRANTED",
            (50, frame.shape[0] // 2),
            cv2.FONT_HERSHEY_DUPLEX, 2, (255, 255, 255), 3
        )
        cv2.imshow('Video', success_frame)
        cv2.waitKey(2000) # Show for 2 seconds
        break # Quit the loop successfully

    # Check for failure
    if consecutive_failures >= FAILURE_THRESHOLD:
        print("Access Denied! Unknown user.")
        # Show "ACCESS DENIED" on the screen
        error_frame = cv2.putText(
            cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), cv2.FILLED),
            "ACCESS DENIED",
            (50, frame.shape[0] // 2),
            cv2.FONT_HERSHEY_DUPLEX, 2, (255, 255, 255), 3
        )
        cv2.imshow('Video', error_frame)
        cv2.waitKey(2000) # Show for 2 seconds
        break # Quit the loop on failure

    # Display the live feed
    cv2.imshow('Video', frame)

    # Allow quitting manually
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release handle to the webcam
video.release()
cv2.destroyAllWindows()

# Exit with a success or error code
if consecutive_successes >= SUCCESS_THRESHOLD:
    sys.exit(0) # Exit with code 0 (success)
else:
    sys.exit(1) # Exit with code 1 (failure)