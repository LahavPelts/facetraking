__author__ = 'lahav pelts'

# Tests for the decisions between the camera and the screen. They need no camera and no models.

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from face_hand_emotion_tracking import EmotionStabilizer, FaceTrackState, predict_emotion  # noqa: E402
from servo_link import servo_message  # noqa: E402

SMILE = {"mouthSmileLeft": 0.9, "mouthSmileRight": 0.8}


def test_servo_message_ends_the_line():
    assert servo_message(400, 200, 0) == b"X400Y200Z0\n"


@pytest.mark.parametrize("scores, emotion", [
    ({}, "Neutral"),
    (SMILE, "Happy"),
    ({"jawOpen": 0.7, "browInnerUp": 0.5}, "Surprised"),
    ({"browDownLeft": 0.6, "noseSneerRight": 0.3}, "Angry"),
    ({"eyeSquintLeft": 0.5, "noseSneerLeft": 0.4}, "Disgusted"),
    ({"mouthFrownLeft": 0.6, "browDownRight": 0.3}, "Sad"),
    ({**SMILE, "jawOpen": 0.4}, "Neutral"),  # a wide open mouth isn't counted as a smile
])
def test_predicted_emotion(scores, emotion):
    assert predict_emotion(scores) == emotion


def test_emotion_changes_only_after_several_frames_in_a_row():
    stabilizer = EmotionStabilizer(alpha=1.0, debounce_frames=3)
    assert [stabilizer.update(SMILE) for _ in range(3)] == ["Neutral", "Neutral", "Happy"]
    neutral = {name: 0.0 for name in SMILE}
    assert stabilizer.update(neutral) == "Happy"  # one odd frame doesn't change the label
    assert stabilizer.update(SMILE) == "Happy"


def test_a_short_dropout_keeps_the_last_face():
    state = FaceTrackState(grace_frames=2)
    assert state.update("face", SMILE) == (True, "face", SMILE)
    assert [state.update(None, {})[0] for _ in range(3)] == [True, True, False]
    assert state.update("face again", {})[0] is True
