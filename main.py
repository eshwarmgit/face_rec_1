import face_recognition as fr
import cv2
import numpy as np
import os
import datetime
import csv
from tkinter import *
from tkinter import messagebox

attendance_log = {}
ATTENDANCE_FILE = "attendance.csv"

LECTURE_HOURS = [
    ((8, 0), "Period 1"),
    ((8, 50), "Period 2"),
    ((9, 50), "Period 3"),
    ((10, 40), "Period 4"),
    ((11, 30), "Period 5"),
    ((12, 20), "Period 6"),
    ((13, 10), "Period 7")
]

DAILY_LECTURES = {
    "Monday": ["DBMS", "DAA", "ToT", "AI", "URV", "PQT", "SE"],
    "Tuesday": ["DAA/DBMS Lab", "ToT", "DAA/DBMS Lab", "DAA/DBMS Lab", "LIB", "COUNSELLING", ""],
    "Wednesday": ["AI", "ToT", "CTS", "PQT", "ToT", "CLUB ACTIVITY", ""],
    "Thursday": ["URV", "DBMS", "DAA", "PQT", "", "", ""],
    "Friday": ["PQT", "AI", "CTS", "DAA", "URV", "", ""]
}

def get_current_lecture():
    now = datetime.datetime.now()
    for i, ((hour, minute), _) in reversed(list(enumerate(LECTURE_HOURS))):
        if now.hour > hour or (now.hour == hour and now.minute >= minute):
            return i
    return None

def get_lecture_name(index):
    day_name = datetime.datetime.now().strftime("%A")
    return DAILY_LECTURES.get(day_name, [""] * len(LECTURE_HOURS))[index]

def load_known_faces():
    path = "./train/"
    known_names = []
    known_name_encodings = []

    images = os.listdir(path)
    for img in images:
        image_path = os.path.join(path, img)
        image = fr.load_image_file(image_path)
        encodings = fr.face_encodings(image)

        if encodings:
            known_name_encodings.append(encodings[0])
            known_names.append(os.path.splitext(img)[0].capitalize())
        else:
            print(f"Warning: No face found in {img}, skipping.")

    return known_names, known_name_encodings

def mark_attendance(name):
    global attendance_log
    current_lecture = get_current_lecture()
    if current_lecture is None:
        return

    if name not in attendance_log:
        attendance_log[name] = set()

    if current_lecture not in attendance_log[name]:
        attendance_log[name].add(current_lecture)
        mark_csv_attendance(name, current_lecture)

def mark_csv_attendance(name, lecture_hour):
    now = datetime.datetime.now()
    current_date = now.strftime("%Y-%m-%d")

    hour, minute = LECTURE_HOURS[lecture_hour][0]
    lecture_time = f"Lecture {lecture_hour + 1} ({hour:02d}:{minute:02d})"
    lecture_name = get_lecture_name(lecture_hour)

    with open(ATTENDANCE_FILE, mode="a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([current_date, lecture_time, lecture_name, name, "Present"])

    print(f"Marked: {current_date}, {lecture_time}, {lecture_name}, {name}")

def capture_and_save_image():
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        cv2.imshow('Press "s" to save image | "q" to quit', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            name = name_entry.get().strip().capitalize()
            if name:
                save_path = f"./train/{name}.jpg"
                cv2.imwrite(save_path, frame)
                messagebox.showinfo("Success", f"Image saved as {save_path}")
                break
            else:
                messagebox.showwarning("Input Error", "Enter a name before saving.")
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def recognize_faces_in_camera():
    known_names, known_encodings = load_known_faces()

    if not known_encodings:
        messagebox.showerror("Error", "No valid training images found in ./train/")
        return

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        face_locations = fr.face_locations(rgb_frame)
        face_encodings = fr.face_encodings(rgb_frame, face_locations)

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            distances = fr.face_distance(known_encodings, face_encoding)
            best_match = np.argmin(distances)
            matches = fr.compare_faces(known_encodings, face_encoding)

            name = "Unknown"
            if matches[best_match]:
                name = known_names[best_match]
                mark_attendance(name)

            cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
            cv2.rectangle(frame, (left, bottom - 20), (right, bottom), (0, 0, 255), cv2.FILLED)
            cv2.putText(frame, name, (left + 6, bottom - 6),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow('Press "q" to quit', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def setup_csv():
    if not os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Date", "Lecture Hour", "Lecture Name", "Student Name", "Status"])

def ensure_train_folder_exists():
    if not os.path.exists("./train/"):
        os.makedirs("./train/")

def main_menu():
    setup_csv()
    ensure_train_folder_exists()

    root = Tk()
    root.title("Face Recognition Attendance System")
    root.geometry("320x250")

    global name_entry
    Label(root, text="Enter Name:").pack(pady=10)
    name_entry = Entry(root)
    name_entry.pack(pady=5)

    Button(root, text="Capture and Save Image", command=capture_and_save_image).pack(pady=10)
    Button(root, text="Recognize Faces", command=recognize_faces_in_camera).pack(pady=10)
    Button(root, text="Quit", command=root.quit).pack(pady=10)

    root.mainloop()

if __name__ == "__main__":
    main_menu()
