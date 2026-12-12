import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


def create_hands_detector(min_det=0.6, min_track=0.6):
    return mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=min_det,
        min_tracking_confidence=min_track,
    )


def extract_single_hand(hand_landmarks) -> np.ndarray:
    """Trích xuất 21 điểm khớp (x, y, z) chuẩn hóa khung hình của 1 bàn tay -> (63,)."""
    return np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32,
    ).flatten()


def extract_keypoints(results) -> np.ndarray:
    """
    Trả về vector 126 chiều cố định: [Tay trái (63), Tay phải (63)].
    Giữ nguyên toàn bộ quỹ đạo không gian và tương quan vị trí giữa 2 tay.
    """
    left_hand = np.zeros(63, dtype=np.float32)
    right_hand = np.zeros(63, dtype=np.float32)
    has_left, has_right = False, False

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_lm, handedness in zip(
            results.multi_hand_landmarks, results.multi_handedness
        ):
            label = handedness.classification[0].label
            vec = extract_single_hand(hand_lm)

            if label == "Left" and not has_left:
                left_hand = vec
                has_left = True
            elif label == "Right" and not has_right:
                right_hand = vec
                has_right = True
            elif not has_left:
                left_hand = vec
                has_left = True
            elif not has_right:
                right_hand = vec
                has_right = True

    return np.concatenate([left_hand, right_hand])


def draw_hand_landmarks(frame, results):
    if results.multi_hand_landmarks:
        for hand_lm in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_lm,
                mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style(),
            )