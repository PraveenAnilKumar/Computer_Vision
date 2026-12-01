"""

Simple Face Recognition with Opencv
------------------------------------------------------------------------------------------
Steps:
    1. Collect   -> take ~50 photos of a person's face from the webcam
    2. Train     -> teach the recognizer who is who 
    3. Recognize -> open the webcam and show names on detected faces 

Install first:
    pip install opencv-contrib-python numpy

"""

import os 
import cv2
import numpy as np

DATASET_DIR = "dataset"              # folder where face photos are saved
MODEL_FILE = "face_model.yml"        # trained model file   
LABELS_FILE = "labels.txt"           # maps ID numbers to names

# Haar Cascade = opencv's ready-made face detector (comes with OpenCV)
face_detector  = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

#---------------------------------------------------------------------------------------------------------------------------
# Step 1: Collect face images from webcam
#---------------------------------------------------------------------------------------------------------------------------

def collect_faces(name, num_samples=50):
    person_dir = os.path.join(DATASET_DIR, name)
    os.makedirs(person_dir, exist_ok=True)

    cam = cv2.VideoCapture(0)                 # 0 = default webcam
    count = 0
    print(f"Look at the camer, {name}. Collecting {num_samples} images... (press 'q' to stop)") 

    while count < num_samples:
        ok, frame = cam.read()
        if not ok:
            print("Could not read from webcam")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            if count >= num_samples:
                break
            count += 1
            face_img = cv2.resize(gray[y:y + h, x:x + w], (200, 200))  # 200x200
            cv2.imwrite(os.path.join(person_dir, f"{count}.jpg"), face_img)
            cv2.rectangle(frame, (x, y), (x + w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"{count}/{num_samples}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            cv2.imshow("collecting Faces", frame)
            if cv2.waitKey(100) & 0xff == ord("q"):
                break
        cam.release()
        cv2.destroyAllWindows()
        print(f"Saved {count} images in '{person_dir}'")


#----------------------------------------------------------------------------------------------------------------------------------------
# Step 2: Train the Recognizer
#----------------------------------------------------------------------------------------------------------------------------------------

def train_model():
    faces, ids, names = [], [], []

    if not os.path.isdir(DATASET_DIR):
        print("No dataset folder found. Run 'Collect faces' first.")
        return

    # Each sub-folder in dataset/ is one person
    people = [p for p in sorted(os.listdir(DATASET_DIR))
              if os.path.isdir(os.path.join(DATASET_DIR, p))]

    for person_id, person_name in enumerate(people):
        person_dir = os.path.join(DATASET_DIR, person_name)
        names.append(person_name)

        for file in os.listdir(person_dir):
            img = cv2.imread(os.path.join(person_dir, file), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                faces.append(img)
                ids.append(person_id)

    if not faces:
        print("No images found. Run 'Collect faces' first.")
        return

    # LBPH = Local Binary Patterns Histogram
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(ids))
    recognizer.save(MODEL_FILE)

    with open(LABELS_FILE, "w") as f:
        f.write("\n".join(names))
    print(f"Training done! {len(faces)} images, {len(names)} people: {names}")

#------------------------------------------------------------------------------------------------------------------------------------------
# Step 3: Recognize faces live
#-------------------------------------------------------------------------------------------------------------------------------------------

def recognize_faces():
    if not os.path.exists(MODEL_FILE):
        print("No trained model found. Run 'Train model' first.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_FILE)
    with open(LABELS_FILE) as f:
        names = f.read().splitlines()

    cam = cv2.VideoCapture(0)
    print("Recognizing... press 'q' to quit")

    while True:
        ok, frame = cam.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            face_img = cv2.resize(gray[y:y + h, x:x +w], (200, 200))
            person_id, distance = recognizer.predict(face_img)

            # Lower distance = better match. ~70 is a resonable cut-off.
            if distance < 70:
                label = f"{names[person_id]} ({int(distance)})"
                color = (0, 255, 0)    #green
            else:
                label = "Unknown"
                color = (0, 0, 255)    #red

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label, (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


        cv2.imshow("Face Recognition", frame)
        if cv2.waitKey(1) & 0xff == ord("q"):
            break
    cam.release()
    cv2.destroyAllWindows()


#---------------------------------------------------------------------------------------------------------------------------------------------
# Simple menu
#--------------------------------------------------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    while True:
        print("\n=== Face Recognition Menu ===")
        print("1. Collect faces")
        print("2. Train model")
        print("3. Recognize faces")
        print("4. Exit")
        choice = input("Choose (1-4): ").strip()

        if choice == "1":
            collect_faces(input("Enter person's name: ").strip())
        elif choice == "2":
            train_model()
        elif choice == "3":
            recognize_faces()
        elif choice == "4":
            break
        else:
            print("Invalid Choice")
