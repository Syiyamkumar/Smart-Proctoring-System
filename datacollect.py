import cv2
import os
import time
import numpy as np

def collect_face_data():
    # Initialize video capture with error handling
    video = cv2.VideoCapture(0)
    if not video.isOpened():
        print("❌ Error: Could not access camera. Please check if it's connected and not being used by another application.")
        return
    
    # Load the pre-trained face detector with error handling
    cascade_path = 'haarcascade_frontalface_default.xml'
    if not os.path.exists(cascade_path):
        print(f"❌ Error: Face detector file '{cascade_path}' not found.")
        print("Please download it from OpenCV GitHub and place it in the same directory.")
        video.release()
        return
    
    facedetect = cv2.CascadeClassifier(cascade_path)
    if facedetect.empty():
        print("❌ Error: Could not load face detector.")
        video.release()
        return

    # Get username with validation
    while True:
        nameID = input("👤 Enter your name: ").strip().lower()
        if not nameID:
            print("❌ Name cannot be empty. Please try again.")
            continue
            
        path = os.path.join('images', nameID)
        
        if os.path.exists(path):
            print("⚠️  Name already exists.")
            overwrite = input("Do you want to (o)verwrite existing images or (c)hoose a different name? [o/c]: ").lower()
            if overwrite == 'o':
                # Remove existing images but keep directory
                for file in os.listdir(path):
                    if file.endswith(('.jpg', '.jpeg', '.png')):
                        os.remove(os.path.join(path, file))
                break
            else:
                continue
        else:
            os.makedirs(path, exist_ok=True)
            break

    print(f"\n✅ Registered user: {nameID}")
    print("📁 Images will be saved in:", path)

    # Configuration
    TOTAL_IMAGES = 20  # Reasonable number for training
    IMAGE_QUALITY_THRESHOLD = 10000  # Minimum face area for quality check

    def display_instructions(frame, message, color=(0, 255, 0), y_position=30):
        """Display instructions on the frame"""
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_size = cv2.getTextSize(message, font, 0.7, 2)[0]
        text_x = (frame.shape[1] - text_size[0]) // 2
        cv2.putText(frame, message, (text_x, y_position), font, 0.7, color, 2)

    def get_face_quality(face_region):
        """Check if face image has sufficient quality"""
        # Convert to grayscale for quality assessment
        gray_face = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
        # Calculate variance of Laplacian as blur measure
        fm = cv2.Laplacian(gray_face, cv2.CV_64F).var()
        return fm > 50  # Threshold for blur detection

    # Wait for start
    print("\n🎯 Press 's' to start capturing when you're ready")
    print("📷 Look directly at the camera with good lighting")
    print("⏹️  Press 'q' to quit anytime\n")

    start = False
    while not start:
        ret, frame = video.read()
        if not ret:
            print("❌ Failed to capture frame")
            break
        
        # Display start instructions
        display_instructions(frame, "Press 'S' to Start Capture", (0, 255, 255))
        
        # Show face detection preview
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = facedetect.detectMultiScale(gray, 1.3, 5)
        
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            display_instructions(frame, "Face detected! Ready to capture", (0, 255, 0))
        
        cv2.imshow("Face Registration - Press 'S' to Start", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            start = True
        elif key == ord('q'):
            print("👋 Registration cancelled.")
            video.release()
            cv2.destroyAllWindows()
            return

    # Main capture loop
    count = 0
    last_capture_time = 0
    CAPTURE_DELAY = 0.3  # Reduced delay for better UX

    print(f"\n🔄 Capturing {TOTAL_IMAGES} images...")
    
    while count < TOTAL_IMAGES:
        ret, frame = video.read()
        if not ret:
            print("❌ Failed to capture frame")
            break

        current_time = time.time()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = facedetect.detectMultiScale(gray, 1.3, 5)
        
        # Process faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Check if enough time has passed since last capture
            if current_time - last_capture_time >= CAPTURE_DELAY:
                # Check face size for quality
                if w * h > IMAGE_QUALITY_THRESHOLD:
                    face_region = frame[y:y+h, x:x+w]
                    
                    if get_face_quality(face_region):
                        count += 1
                        filename = os.path.join(path, f'{count}.jpg')
                        cv2.imwrite(filename, face_region)
                        
                        print(f"✅ Captured image {count}/{TOTAL_IMAGES}")
                        last_capture_time = current_time
                        
                        # Visual feedback
                        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 3)
                    else:
                        print(f"⚠️  Image {count+1} rejected - too blurry")
                else:
                    print(f"⚠️  Face too small - move closer to camera")

        # Display progress and instructions
        progress = f"Progress: {count}/{TOTAL_IMAGES}"
        display_instructions(frame, progress, (255, 255, 0))
        display_instructions(frame, "Press 'Q' to quit", (0, 255, 255), 60)  # Fixed: added y_position parameter
        
        cv2.imshow("Face Registration - Capturing...", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("⏹️  Capture interrupted by user")
            break

    # Cleanup
    video.release()
    cv2.destroyAllWindows()
    
    # Summary
    print(f"\n🎉 Registration completed!")
    print(f"📊 Successfully captured {count} images")
    print(f"💾 Images saved in: {path}")
    
    if count >= 10:  # Minimum for decent training
        print("✅ Sufficient images for authentication training")
    else:
        print("⚠️  Low number of images - authentication may be less reliable")
    
    print("\n🚀 You can now run the proctoring system with: python app.py")

if __name__ == "__main__":
    print("=" * 50)
    print("🧠 FACE REGISTRATION SYSTEM")
    print("=" * 50)
    
    # Create images directory if it doesn't exist
    os.makedirs('images', exist_ok=True)
    
    try:
        collect_face_data()
    except KeyboardInterrupt:
        print("\n👋 Registration cancelled by user.")
    except Exception as e:
        print(f"❌ An error occurred: {str(e)}")