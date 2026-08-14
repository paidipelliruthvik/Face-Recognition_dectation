import face_recognition
import cv2
import os

def read_img(path):
    img = cv2.imread(path)
    if img is None:
        print("Cannot read:", path)
        return None

    h, w = img.shape[:2]
    width = 500
    ratio = width / float(w)
    height = int(h * ratio)
    return cv2.resize(img, (width, height))


known_encodings = []
known_names = []

known_dir = "known"

for file in os.listdir(known_dir):
    path = os.path.join(known_dir, file)
    img = read_img(path)

    if img is None:
        continue

    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(rgb_img)

    if encodings:
        known_encodings.append(encodings[0])
        known_names.append(os.path.splitext(file)[0])


unknown_dir = "unknown"

for file in os.listdir(unknown_dir):
    print("Processing:", file)

    path = os.path.join(unknown_dir, file)
    img = read_img(path)

    if img is None:
        continue

    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    locations = face_recognition.face_locations(rgb_img)
    encodings = face_recognition.face_encodings(rgb_img, locations)

    for encoding, location in zip(encodings, locations):
        results = face_recognition.compare_faces(
            known_encodings,
            encoding
        )

        name = "Unknown"

        distances = face_recognition.face_distance(
            known_encodings,
            encoding
        )

        if len(distances) > 0:
            best_match = distances.argmin()

            if results[best_match]:
                name = known_names[best_match]

        top, right, bottom, left = location

        cv2.rectangle(
            img,
            (left, top),
            (right, bottom),
            (0, 0, 255),
            2
        )

        cv2.putText(
            img,
            name,
            (left, bottom + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

    cv2.imshow("Face Recognition", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
