import sys
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src import config, landmarks


def draw_vietnamese_text(frame, text, pos, font_size=26, color=(255, 255, 255)):
    """Hiển thị tiếng Việt có dấu sắc nét lên khung hình OpenCV."""
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", font_size)
    except Exception:
        cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
        return frame

    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    # Chuyển BGR -> RGB cho PIL
    rgb_color = (color[2], color[1], color[0])
    draw.text(pos, text, font=font, fill=rgb_color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def open_camera():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Không mở được Webcam! Kiểm tra lại kết nối camera.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def collect_for_actions(target_actions):
    config.DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    cap = open_camera()
    detector = landmarks.create_hands_detector(min_det=0.6, min_track=0.6)

    print("=== BẮT ĐẦU THU THẬP DỮ LIỆU VSL (G2.1) ===")
    print("Phím điều khiển: [SPACE] Bắt đầu từ hiện tại | [R] Quay lại mẫu trước | [N] Bỏ qua từ | [Q] Thoát")

    quit_all = False

    for action_idx, action in enumerate(target_actions):
        if quit_all:
            break

        action_dir = config.DATA_RAW_DIR / action
        action_dir.mkdir(parents=True, exist_ok=True)
        vi_name = config.LABEL_TO_VI[action]

        # Kiểm tra các mẫu đã thu trước đó để hỗ trợ Auto-Resume
        existing = sorted(
            [int(p.stem) for p in action_dir.glob("*.npy") if p.stem.isdigit()]
        )
        start_seq = 0
        while start_seq in existing and start_seq < config.NO_SEQUENCES:
            start_seq += 1

        if start_seq >= config.NO_SEQUENCES:
            print(f"[ĐÃ ĐỦ {config.NO_SEQUENCES}/{config.NO_SEQUENCES}] Bỏ qua từ: {action} ({vi_name})")
            continue

        # Màn hình chờ sẵn sàng trước khi quay từ mới
        started = False
        while not started and not quit_all:
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = detector.process(rgb)
            landmarks.draw_hand_landmarks(frame, results)

            cv2.rectangle(frame, (0, 0), (640, 125), (27, 54, 93), -1)
            frame = draw_vietnamese_text(
                frame,
                f"TỪ [{action_idx + 1}/{len(target_actions)}]: {vi_name.upper()} ({action})",
                (15, 10),
                font_size=24,
                color=(0, 255, 255),
            )
            frame = draw_vietnamese_text(
                frame,
                f"Tiến độ hiện tại: {start_seq}/{config.NO_SEQUENCES} mẫu",
                (15, 48),
                font_size=20,
                color=(255, 255, 255),
            )
            frame = draw_vietnamese_text(
                frame,
                "Nhấn [SPACE] để bắt đầu quay | [N] Bỏ qua | [Q] Thoát",
                (15, 84),
                font_size=18,
                color=(144, 238, 144),
            )

            cv2.imshow("G2.1 - Thu thap du lieu VSL (QIPEDC)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                started = True
            elif key == ord("n"):
                break
            elif key == ord("q"):
                quit_all = True

        if not started or quit_all:
            continue

        seq = start_seq
        status_msg = ""
        status_color = (0, 255, 0)

        while seq < config.NO_SEQUENCES and not quit_all:
            # 1. Khoảng nghỉ chuẩn bị 1.1 giây giữa các chuỗi để đặt lại tư thế tay
            prep_start = time.time()
            skip_word = False
            while time.time() - prep_start < 1.1:
                ret, frame = cap.read()
                if not ret:
                    continue
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = detector.process(rgb)
                landmarks.draw_hand_landmarks(frame, results)

                remain = max(0.0, 1.1 - (time.time() - prep_start))
                cv2.rectangle(frame, (0, 0), (640, 115), (40, 40, 40), -1)
                frame = draw_vietnamese_text(
                    frame,
                    f"Từ: {vi_name} | Chuẩn bị mẫu {seq + 1}/{config.NO_SEQUENCES} ({remain:.1f}s)",
                    (15, 12),
                    font_size=22,
                    color=(0, 215, 255),
                )
                if status_msg:
                    frame = draw_vietnamese_text(
                        frame, status_msg, (15, 52), font_size=19, color=status_color
                    )
                frame = draw_vietnamese_text(
                    frame,
                    "[R] Quay lại mẫu trước | [N] Qua từ tiếp | [Q] Lưu & Thoát",
                    (15, 84),
                    font_size=17,
                    color=(200, 200, 200),
                )
                cv2.imshow("G2.1 - Thu thap du lieu VSL (QIPEDC)", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    quit_all = True
                    break
                elif key == ord("n"):
                    skip_word = True
                    break
                elif key == ord("r") and seq > 0:
                    seq -= 1
                    status_msg = f"Đã lùi về quay lại mẫu {seq + 1}"
                    status_color = (0, 165, 255)
                    prep_start = time.time()

            if quit_all or skip_word:
                break

            # 2. Ghi chính xác 30 khung hình cho 1 chuỗi ký hiệu
            sequence_data = []
            valid_hand_frames = 0

            while len(sequence_data) < config.SEQUENCE_LENGTH:
                ret, frame = cap.read()
                if not ret:
                    continue
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = detector.process(rgb)
                landmarks.draw_hand_landmarks(frame, results)

                keypoints = landmarks.extract_keypoints(results)
                if np.any(keypoints != 0):
                    valid_hand_frames += 1
                sequence_data.append(keypoints)

                frame_idx = len(sequence_data)
                cv2.rectangle(frame, (0, 0), (640, 95), (0, 100, 0), -1)
                frame = draw_vietnamese_text(
                    frame,
                    f"ĐANG GHI HÌNH: {vi_name} — Mẫu {seq + 1}/{config.NO_SEQUENCES}",
                    (15, 12),
                    font_size=22,
                    color=(255, 255, 255),
                )
                frame = draw_vietnamese_text(
                    frame,
                    f"Khung hình: {frame_idx}/{config.SEQUENCE_LENGTH} | Khung thấy tay: {valid_hand_frames}",
                    (15, 50),
                    font_size=20,
                    color=(144, 238, 144),
                )
                cv2.imshow("G2.1 - Thu thap du lieu VSL (QIPEDC)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    quit_all = True
                    break

            if quit_all:
                break

            # 3. Kiểm tra chất lượng mẫu: yêu cầu ít nhất 15/30 frame phát hiện được tay
            if valid_hand_frames < 15:
                status_msg = f"Cảnh báo: Chỉ thấy tay {valid_hand_frames}/30 frame! Tự động quay lại mẫu {seq + 1}."
                status_color = (0, 0, 255)
                continue

            np.save(action_dir / f"{seq}.npy", np.array(sequence_data, dtype=np.float32))
            status_msg = f"Đã lưu mẫu {seq + 1}/{config.NO_SEQUENCES} ({valid_hand_frames}/30 frame có tay)"
            status_color = (0, 255, 0)
            seq += 1

    detector.close()
    cap.release()
    cv2.destroyAllWindows()
    print("=== KẾT THÚC PHIÊN THU THẬP DỮ LIỆU ===")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        selected = [w for w in sys.argv[1:] if w in config.ACTIONS]
        if not selected:
            print("Tên nhãn không hợp lệ. Danh sách nhãn:", config.ACTIONS)
            sys.exit(1)
        collect_for_actions(selected)
    else:
        collect_for_actions(config.ACTIONS)