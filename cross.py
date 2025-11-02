import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
import time
import tkinter as tk
from tkinter import messagebox
import collections  # <-- ADDED FOR SMOOTHING

# --- Proctoring Settings ---
VIOLATION_LIMIT = 3         # Elimated after this many violations
TIME_AWAY_LIMIT_SEC = 1.0   # Seconds allowed to look away
# ---------------------------

# Calibrated "at-screen" range from your previous tests
# Anything OUTSIDE this range will be counted as "looking away".
AT_SCREEN_LOWER_BOUND = 0.67 
AT_SCREEN_UPPER_BOUND = 0.73

# Set these values to show/hide certain vectors of the estimation
draw_gaze = True
draw_full_axis = True
draw_headpose = False

# Gaze Score multiplier
x_score_multiplier = 10
y_score_multiplier = 10

# Threshold of how close scores should be to average between frames
threshold = .3

# Threshold for flattening the graph
change_threshold = 0.5
flatten_elevation = 1.0

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False,
    refine_landmarks=True,
    max_num_faces=2,
    min_detection_confidence=0.5)
cap = cv2.VideoCapture(0)

face_3d = np.array([
    [0.0, 0.0, 0.0],            # Nose tip
    [0.0, -330.0, -65.0],       # Chin
    [-225.0, 170.0, -135.0],    # Left eye left corner
    [225.0, 170.0, -135.0],     # Right eye right corner
    [-150.0, -150.0, -125.0],   # Left Mouth corner
    [150.0, -150.0, -125.0]     # Right mouth corner
    ], dtype=np.float64)

# Reposition left eye corner to be the origin
leye_3d = np.array(face_3d)
leye_3d[:,0] += 225
leye_3d[:,1] -= 175
leye_3d[:,2] += 135

# Reposition right eye corner to be the origin
reye_3d = np.array(face_3d)
reye_3d[:,0] -= 225
reye_3d[:,1] -= 175
reye_3d[:,2] += 135

# Gaze scores from the previous frame
last_lx, last_rx = 0, 0
last_ly, last_ry = 0, 0

# To store general gaze distance data for plotting
general_gaze_distance = []

frame_count = 0

# --- Proctoring Variables ---
gaze_away_frame_count = 0       # Total frames looking away
consecutive_away_frames = 0     # Consecutive frames away (for 1-sec rule)
violation_count = 0             # Number of times user looked away > 1 sec
is_currently_in_violation = False # Flag to count violation only once
eliminated = False              # Flag to stop the program
frames_per_second = 30          # Default FPS, will be updated live

# --- SMOOTHING VARIABLES ---
SMOOTHING_WINDOW_SIZE = 5 # Frames to average over. 5 is a good start.
gaze_history = collections.deque(maxlen=SMOOTHING_WINDOW_SIZE)
smoothed_gaze = 0.0
# ------------------------------

started = False
start_time = 0.0

while cap.isOpened():
    success, img = cap.read()

    # Flip + convert img from BGR to RGB
    img = cv2.cvtColor(cv2.flip(img, 1), cv2.COLOR_BGR2RGB)

    # To improve performance
    img.flags.writeable = False
    
    # Get the result
    results = face_mesh.process(img)
    img.flags.writeable = True
    
    # Convert the color space from RGB to BGR
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    (img_h, img_w, img_c) = img.shape
    face_2d = []

    if not started:
        # Display instructions
        instructions = "Position the crosshair between your eyes. Press 's' to start."
        cv2.putText(img, instructions, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        
        # Draw crosshair
        center_x, center_y = img_w // 2, img_h // 2
        crosshair_length = 10
        crosshair_color = (0, 255, 0)
        cv2.line(img, (center_x - crosshair_length, center_y), (center_x + crosshair_length, center_y), crosshair_color, 2)
        cv2.line(img, (center_x, center_y - crosshair_length), (center_x, center_y + crosshair_length), crosshair_color, 2)
        
        cv2.imshow('Head Pose Estimation', img)

        if cv2.waitKey(1) & 0xFF == ord('s'):
            started = True
            start_time = time.time() # START TIMER
        continue

    if not results.multi_face_landmarks:
      continue 

    for face_landmarks in results.multi_face_landmarks:
        face_2d = []
        for idx, lm in enumerate(face_landmarks.landmark):
            x, y = int(lm.x * img_w), int(lm.y * img_h)
            face_2d.append((x, y))
        
        face_2d_head = np.array([
            face_2d[1], face_2d[199], face_2d[33], face_2d[263], face_2d[61], face_2d[291]
        ], dtype=np.float64)

        face_2d = np.asarray(face_2d)

        # Gaze score calculations (minimized for brevity)
        if (face_2d[243,0] - face_2d[130,0]) != 0:
            lx_score = (face_2d[468,0] - face_2d[130,0]) / (face_2d[243,0] - face_2d[130,0])
            if abs(lx_score - last_lx) < threshold: lx_score = (lx_score + last_lx) / 2
            last_lx = lx_score
        if (face_2d[23,1] - face_2d[27,1]) != 0:
            ly_score = (face_2d[468,1] - face_2d[27,1]) / (face_2d[23,1] - face_2d[27,1])
            if abs(ly_score - last_ly) < threshold: ly_score = (ly_score + last_ly) / 2
            last_ly = ly_score
        if (face_2d[359,0] - face_2d[463,0]) != 0:
            rx_score = (face_2d[473,0] - face_2d[463,0]) / (face_2d[359,0] - face_2d[463,0])
            if abs(rx_score - last_rx) < threshold: rx_score = (rx_score + last_rx) / 2
            last_rx = rx_score
        if (face_2d[253,1] - face_2d[257,1]) != 0:
            ry_score = (face_2d[473,1] - face_2d[257,1]) / (face_2d[253,1] - face_2d[257,1])
            if abs(ry_score - last_ry) < threshold: ry_score = (ry_score + last_ry) / 2
            last_ry = ry_score

        general_gaze = np.sqrt(((lx_score + rx_score) / 2) ** 2 + ((ly_score + ry_score) / 2) ** 2)
        if frame_count > 0 and abs(general_gaze - general_gaze_distance[-1]) > change_threshold:
            general_gaze = flatten_elevation
        
        # Add raw gaze to plot list
        general_gaze_distance.append(general_gaze)

        # --- UPDATED PROCTORING LOGIC (WITH SMOOTHING) ---

        # 1. Calculate smoothed gaze
        gaze_history.append(general_gaze)
        if len(gaze_history) < SMOOTHING_WINDOW_SIZE:
             # Wait for the history buffer to fill up before starting
             continue 
        
        smoothed_gaze = sum(gaze_history) / len(gaze_history)

        # 2. Check if user is looking away (using the smoothed value)
        is_away = smoothed_gaze < AT_SCREEN_LOWER_BOUND or smoothed_gaze > AT_SCREEN_UPPER_BOUND

        if is_away:
            gaze_away_frame_count += 1
            consecutive_away_frames += 1
            
            # 3. Check if they've been away for > 1 second
            if consecutive_away_frames > (frames_per_second * TIME_AWAY_LIMIT_SEC) and not is_currently_in_violation:
                violation_count += 1
                is_currently_in_violation = True # Flag violation to prevent multiple counts
        
        else:
            # User is looking at the screen, reset consecutive counter and flag
            consecutive_away_frames = 0
            is_currently_in_violation = False
        
        # 4. Check for elimination
        if violation_count > VIOLATION_LIMIT:
            eliminated = True
            break # Break from the face_landmarks loop
        
        # --- END PROCTORING LOGIC ---


        # Camera matrix
        focal_length = 1 * img_w
        cam_matrix = np.array([ [focal_length, 0, img_h / 2],
                                [0, focal_length, img_w / 2],
                                [0, 0, 1]])
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        # SolvePnP, Rodrigues, etc. (minimized for brevity)
        _, l_rvec, l_tvec = cv2.solvePnP(leye_3d, face_2d_head, cam_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
        _, r_rvec, r_tvec = cv2.solvePnP(reye_3d, face_2d_head, cam_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
        l_rmat, _ = cv2.Rodrigues(l_rvec)
        r_rmat, _ = cv2.Rodrigues(r_rvec)
        l_gaze_rvec = np.array(l_rvec); l_gaze_rvec[2][0] -= (lx_score-.5) * x_score_multiplier; l_gaze_rvec[0][0] += (ly_score-.5) * y_score_multiplier
        r_gaze_rvec = np.array(r_rvec); r_gaze_rvec[2][0] -= (rx_score-.5) * x_score_multiplier; r_gaze_rvec[0][0] += (ry_score-.5) * y_score_multiplier
        axis = np.float32([[200,0,0], [0,200,0], [0,0,200]]).reshape(-1,3)
        l_axis, _ = cv2.projectPoints(axis, l_rvec, l_tvec, cam_matrix, dist_coeffs)
        l_gaze_axis, _ = cv2.projectPoints(axis, l_gaze_rvec, l_tvec, cam_matrix, dist_coeffs)
        l_corner = face_2d_head[2].astype(np.int32)

        # Drawing gaze lines
        if draw_gaze:
            if draw_full_axis:
                cv2.line(img, l_corner, tuple(np.ravel(l_gaze_axis[0]).astype(np.int32)), (255,0,0), 3)
            cv2.line(img, l_corner, tuple(np.ravel(l_gaze_axis[1]).astype(np.int32)), (0,255,0), 3)
            cv2.line(img, l_corner, tuple(np.ravel(l_gaze_axis[2]).astype(np.int32)), (0,0,255), 3)
        
        r_corner = face_2d_head[3].astype(np.int32)
        r_axis, _ = cv2.projectPoints(axis, r_rvec, r_tvec, cam_matrix, dist_coeffs)
        r_gaze_axis, _ = cv2.projectPoints(axis, r_gaze_rvec, r_tvec, cam_matrix, dist_coeffs)

        if draw_gaze:
            if draw_full_axis:
                cv2.line(img, r_corner, tuple(np.ravel(r_gaze_axis[0]).astype(np.int32)), (255,0,0), 3)
            cv2.line(img, r_corner, tuple(np.ravel(r_gaze_axis[1]).astype(np.int32)), (0,255,0), 3)
            cv2.line(img, r_corner, tuple(np.ravel(r_gaze_axis[2]).astype(np.int32)), (0,0,255), 3)
    
    if eliminated:
        break # Break from the main while loop

    # Draw crosshair
    center_x, center_y = img_w // 2, img_h // 2
    crosshair_length = 10
    crosshair_color = (0, 255, 0)
    cv2.line(img, (center_x - crosshair_length, center_y), (center_x + crosshair_length, center_y), crosshair_color, 2)
    cv2.line(img, (center_x, center_y - crosshair_length), (center_x, center_y + crosshair_length), crosshair_color, 2)


    # --- DISPLAY WARNINGS ON SCREEN ---
    
    # Set text color: Red if in violation, white otherwise
    warning_color = (0, 0, 255) if is_currently_in_violation else (255, 255, 255)

    # Show a big warning if they are *currently* in violation
    if is_currently_in_violation:
        cv2.putText(img, "WARNING: Look at screen!", (10, img_h - 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
    
    # Display current violation count
    cv2.putText(img, f"Violations: {violation_count} / {VIOLATION_LIMIT}", (img_w - 250, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, warning_color, 2, cv2.LINE_AA)
    
    # --- END DISPLAY ---

    cv2.imshow('Head Pose Estimation', img)

    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

    frame_count += 1

    # --- LIVE FPS CALCULATION ---
    elapsed_time = time.time() - start_time
    if elapsed_time > 0:
        frames_per_second = frame_count / elapsed_time
    # ----------------------------


cap.release()
cv2.destroyAllWindows()


# --- Show Elimination Pop-up ---
if eliminated:
    # We need to create a root window to show the messagebox
    root = tk.Tk()
    root.withdraw() # Hide the main window
    messagebox.showerror("Elimination", "You are eliminated")
    root.destroy()
# -------------------------------


# --- CALCULATE AND PRINT FINAL RESULTS ---
total_time_seconds = time.time() - start_time

if total_time_seconds > 0 and frame_count > 0:
    avg_fps = frame_count / total_time_seconds
    time_away_seconds = gaze_away_frame_count / avg_fps

    print("\n--- Gaze Analysis Results ---")
    print(f"Total duration: {total_time_seconds:.2f} seconds")
    print(f"Average FPS: {avg_fps:.2f}")
    print(f"Total violations: {violation_count}")
    print(f"Total frames looking away: {gaze_away_frame_count} (out of {frame_count} total frames)")
    print(f"Estimated time looking away: {time_away_seconds:.2f} seconds")
    print("---------------------------------")
else:
    print("No frames were processed or time was zero. No results to show.")
# ------------------------------------------

# Plot general gaze distance data
# This will still plot the RAW gaze data, which is useful for debugging
plt.figure(figsize=(10, 5))
plt.plot(range(len(general_gaze_distance)), general_gaze_distance, label='General Gaze Distance')
plt.xlabel('Frame')
plt.ylabel('General Gaze Distance')
plt.title('General Gaze Distance Over Time')
plt.legend()
plt.show()