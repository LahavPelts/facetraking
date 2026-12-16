__author__ = 'lahav pelts'
"""Smoke tests: every detector loads its model and runs on a blank frame without crashing.

They don't need a webcam, so they can run in CI and catch broken library versions.
"""

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

BLANK = np.full((480, 640, 3), 128, np.uint8)


def test_hand_tracking_module():
    from HandtrackingModule import handDetector
    handDetector().findHands(BLANK.copy())


def test_face_mesh_module():
    from Facemeshmodule import FaceMeshDetector
    _, faces = FaceMeshDetector().findFaceMesh(BLANK.copy())
    assert faces == []


def test_face_detection_module():
    from FacedetectionModule import FaceDetector
    FaceDetector().findFaces(BLANK.copy())


def test_cvzone_detectors():
    from cvzone.FaceDetectionModule import FaceDetector
    from cvzone.FaceMeshModule import FaceMeshDetector
    FaceDetector().findFaces(BLANK.copy())
    FaceMeshDetector(maxFaces=2).findFaceMesh(BLANK.copy())


def test_face_and_hand_landmarker_models():
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(BLANK, cv2.COLOR_BGR2RGB))
    face_options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=os.path.join(ROOT, "face_landmarker.task")),
        output_face_blendshapes=True,
    )
    with mp_vision.FaceLandmarker.create_from_options(face_options) as landmarker:
        assert landmarker.detect(image).face_landmarks == []
    hand_options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=os.path.join(ROOT, "hand_landmarker.task")),
    )
    with mp_vision.HandLandmarker.create_from_options(hand_options) as landmarker:
        assert landmarker.detect(image).hand_landmarks == []
