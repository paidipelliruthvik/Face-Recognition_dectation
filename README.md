# Face Recognition Project

A Python project that detects and recognizes faces from images.

## Project Structure

```text
Face-Recognition-Project/
├── face_recognition.py
├── requirements.txt
├── README.md
├── .gitignore
├── known/
│   └── Add known person images here
└── unknown/
    └── Add images to test here
```

## Features

- Detects faces in images
- Encodes known faces
- Compares unknown faces with known faces
- Displays the detected person's name
- Labels unmatched faces as Unknown

## Installation

```bash
pip install -r requirements.txt
```

## Add Images

Put known person's images inside the `known` folder.

Example:

```text
known/
├── elon.jpg
├── bill.jpg
└── obama.jpg
```

Put images for testing inside the `unknown` folder.

## Run

```bash
python face_recognition.py
```

## Technologies

- Python
- OpenCV
- face_recognition
- NumPy
