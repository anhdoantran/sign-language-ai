import cv2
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


def normalize_single_hand(hand_landmarks) -> np.ndarray:
    """
    Chuyển 21 khớp tay (x, y, z) về tọa độ tương đối so với cổ tay (điểm 0)
    và chuẩn hóa tỷ lệ theo khoảng cách từ cổ tay (0) đến gốc ngón giữa (9).
    Trả về vector 63 chiều (float32).
    """
    coords = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32,
    )
    wrist = coords[0].copy()
    coords -= wrist  # Đưa cổ tay về gốc (0, 0, 0)

    scale = np.linalg.norm(coords[9])  # Khoảng cách cổ tay -> gốc ngón giữa
    if scale > 1e-6:
        coords /= scale

    return coords.flatten()  # (63,)


def extract_keypoints(results) -> np.ndarray:
    """
    Trả về vector 126 chiều cố định: [Tay trái (63), Tay phải (63)].
    Bàn tay nào không xuất hiện sẽ giữ giá trị 0.
    """
    left_hand = np.zeros(63, dtype=np.float32)
    right_hand = np.zeros(63, dtype=np.float32)
    has_left, has_right = False, False

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_lm, handedness in zip(
            results.multi_hand_landmarks, results.multi_handedness
        ):
            label = handedness.classification[0].label  # "Left" hoặc "Right"
            vec = normalize_single_hand(hand_lm)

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

    return np.concatenate([left_hand, right_hand])  # (126,)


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