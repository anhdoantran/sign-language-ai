import asyncio
import base64
import hashlib
import json
import time
import traceback
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from gtts import gTTS
from pydantic import BaseModel

from src import config, features, landmarks

WEB_DIR = config.BASE_DIR / "web"
AUDIO_CACHE_DIR = WEB_DIR / "audio_cache"
WEB_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="VSL Real-Time Translator (100 Words)")

app.mount(
    "/audio_cache",
    StaticFiles(directory=str(AUDIO_CACHE_DIR)),
    name="audio_cache",
)

LABEL_MAP = config.load_label_map()
MODEL_PATH = config.MODELS_DIR / "best_model.keras"
META_PATH = config.MODELS_DIR / "best_model_meta.json"

print(f"Đang nạp mô hình tốt nhất: {MODEL_PATH} ...")
MODEL = tf.keras.models.load_model(MODEL_PATH)
_ = MODEL(np.zeros((1, config.SEQUENCE_LENGTH, 378), dtype=np.float32), training=False)

MODEL_META = {}
if META_PATH.exists():
    with open(META_PATH, "r", encoding="utf-8") as f:
        MODEL_META = json.load(f)
print("Mô hình đã sẵn sàng phục vụ!")


class TTSRequest(BaseModel):
    text: str


@app.get("/")
def serve_home():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/info")
def get_info():
    words = []
    for k_str in sorted(LABEL_MAP.keys(), key=lambda x: int(x)):
        idx = int(k_str)
        vid_file = config.SAMPLE_VIDEOS_DIR / f"{idx:03d}.mp4"
        words.append(
            {
                "id": idx,
                "gloss": LABEL_MAP[k_str]["gloss"],
                "stream_url": f"/api/sample_stream/{idx}" if vid_file.exists() else None,
            }
        )
    return {
        "model_meta": MODEL_META,
        "num_classes": len(words),
        "sequence_length": config.SEQUENCE_LENGTH,
        "words": words,
    }


@app.get("/api/sample_stream/{word_id}")
async def stream_sample_video(word_id: int):
    """Phát luồng MJPEG lặp lại bằng OpenCV để Chrome/Edge xem mượt mọi video mp4v."""
    vid_path = config.SAMPLE_VIDEOS_DIR / f"{word_id:03d}.mp4"
    if not vid_path.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy video mẫu.")

    cap = cv2.VideoCapture(str(vid_path))
    frames_jpeg = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ok:
            frames_jpeg.append(buf.tobytes())
    cap.release()

    if not frames_jpeg:
        raise HTTPException(status_code=400, detail="Video mẫu rỗng.")

    async def frame_generator():
        try:
            while True:
                for jpg in frames_jpeg:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                    )
                    await asyncio.sleep(0.065)  # ~15 FPS vừa mắt để bắt chước theo
                await asyncio.sleep(0.45)       # Nghỉ ngắn giữa 2 lượt lặp
        except asyncio.CancelledError:
            return

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/api/tts")
def synthesize_speech(req: TTSRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Văn bản trống.")

    key = hashlib.md5(text.encode("utf-8")).hexdigest()
    mp3_path = AUDIO_CACHE_DIR / f"{key}.mp3"

    if not mp3_path.exists():
        try:
            tts = gTTS(text=text, lang="vi", slow=False)
            tts.save(str(mp3_path))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Lỗi gTTS: {e}")

    return {"audio_url": f"/audio_cache/{key}.mp3", "text": text}


@app.get("/api/test_sample/{word_id}")
def test_sample_video(word_id: int):
    """Chạy trực tiếp best_model.keras trên 1 video mẫu trong thư viện 100 từ."""
    vid_path = config.SAMPLE_VIDEOS_DIR / f"{word_id:03d}.mp4"
    if not vid_path.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy video mẫu.")

    try:
        cap = cv2.VideoCapture(str(vid_path))
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()

        if not frames:
            raise HTTPException(status_code=400, detail="Không đọc được khung hình video.")

        detector = landmarks.create_hand_landmarker(running_mode="VIDEO")
        try:
            indices = np.linspace(0, len(frames) - 1, config.SEQUENCE_LENGTH).astype(int)
            seq = np.zeros((config.SEQUENCE_LENGTH, config.NUM_FEATURES), dtype=np.float32)
            ts_ms = 0
            for t, idx in enumerate(indices):
                ts_ms += 33
                rgb = np.ascontiguousarray(cv2.cvtColor(frames[idx], cv2.COLOR_BGR2RGB))
                res = detector.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms
                )
                seq[t] = landmarks.extract_126_from_result(res)
        finally:
            detector.close()

        t0 = time.perf_counter()
        feat = features.build_features_sequence(seq)
        probs = MODEL(feat, training=False).numpy()[0]
        inf_ms = (time.perf_counter() - t0) * 1000.0

        top3_idx = np.argsort(probs)[::-1][:3]
        top3 = [
            {
                "id": int(i),
                "gloss": LABEL_MAP[str(int(i))]["gloss"],
                "confidence": round(float(probs[i]), 4),
            }
            for i in top3_idx
        ]
        return {
            "true_id": word_id,
            "true_gloss": LABEL_MAP[str(word_id)]["gloss"],
            "inference_ms": round(inf_ms, 2),
            "top3": top3,
        }
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")

def pad_to_square(frame: np.ndarray):
    """Đệm viền đen về khung 1:1 để MediaPipe không bị méo tỉ lệ tay trên webcam 4:3."""
    h, w = frame.shape[:2]
    if h == w:
        return frame, 0, 0, h
    size = max(h, w)
    pad_top = (size - h) // 2
    pad_bottom = size - h - pad_top
    pad_left = (size - w) // 2
    pad_right = size - w - pad_left
    padded = cv2.copyMakeBorder(
        frame, pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT, value=(0, 0, 0),
    )
    return padded, pad_left, pad_top, size

@app.websocket("/ws/predict")
async def websocket_predict(ws: WebSocket):
    await ws.accept()
    detector = None
    try:
        detector = landmarks.create_hand_landmarker(running_mode="VIDEO")
    except Exception as e:
        traceback.print_exc()
        await ws.send_json({"error": f"Lỗi khởi tạo MediaPipe: {type(e).__name__}: {e}"})
        await ws.close()
        return

    seq_buffer = deque(maxlen=config.SEQUENCE_LENGTH)
    pred_history = deque(maxlen=3)
    ts_ms = 0
    frame_count = 0
    no_hand_streak = 0
    last_commit_word = ""
    last_commit_time = 0.0

    try:
        while True:
            raw_msg = await ws.receive_text()
            msg = json.loads(raw_msg)

            if msg.get("type") == "reset":
                seq_buffer.clear()
                pred_history.clear()
                no_hand_streak = 0
                last_commit_word = ""
                continue

            img_b64 = msg.get("image", "")
            threshold = float(msg.get("threshold", 0.55))
            if not img_b64:
                continue

            if "," in img_b64:
                img_b64 = img_b64.split(",", 1)[1]

            img_bytes = base64.b64decode(img_b64)
            np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            ts_ms += 40
            frame_count += 1
            h_orig, w_orig = frame.shape[:2]
            sq_frame, pad_x, pad_y, sq_size = pad_to_square(frame)
            rgb = np.ascontiguousarray(cv2.cvtColor(sq_frame, cv2.COLOR_BGR2RGB))
            res = detector.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms
            )

            kp = landmarks.extract_126_from_result(res)
            has_hand = bool(np.any(kp != 0.0))

            # Quy đổi lại tọa độ khung xương về khung 4:3 để vẽ khớp 100% lên tay thật
            hands_xy = []
            if res and res.hand_landmarks:
                for h_lms in res.hand_landmarks:
                    hands_xy.append(
                        [
                            [
                                round((lm.x * sq_size - pad_x) / w_orig, 4),
                                round((lm.y * sq_size - pad_y) / h_orig, 4),
                            ]
                            for lm in h_lms
                        ]
                    )

            if has_hand:
                no_hand_streak = 0
                seq_buffer.append(kp)
            else:
                no_hand_streak += 1
                if no_hand_streak <= 4 and len(seq_buffer) > 0:
                    seq_buffer.append(kp)
                elif no_hand_streak >= 10:
                    seq_buffer.clear()
                    pred_history.clear()
                    last_commit_word = ""

            top3 = []
            committed_word = None
            inf_ms = 0.0

            if len(seq_buffer) == config.SEQUENCE_LENGTH and frame_count % 2 == 0:
                seq_arr = np.array(seq_buffer, dtype=np.float32)
                active_frames = int(np.sum(np.any(seq_arr != 0.0, axis=1)))

                if active_frames >= 8:
                    t0 = time.perf_counter()
                    feat = features.build_features_sequence(seq_arr)
                    probs = MODEL(feat, training=False).numpy()[0]
                    inf_ms = (time.perf_counter() - t0) * 1000.0

                    top3_idx = np.argsort(probs)[::-1][:3]
                    top3 = [
                        {
                            "id": int(i),
                            "gloss": LABEL_MAP[str(int(i))]["gloss"],
                            "confidence": round(float(probs[i]), 4),
                        }
                        for i in top3_idx
                    ]

                    best_id = int(top3_idx[0])
                    best_conf = float(probs[best_id])
                    if best_conf >= threshold:
                        pred_history.append(best_id)
                        now = time.time()
                        if len(pred_history) == 3 and len(set(pred_history)) == 1:
                            word_text = LABEL_MAP[str(best_id)]["gloss"]
                            if word_text != last_commit_word or (now - last_commit_time) > 2.2:
                                committed_word = word_text
                                last_commit_word = word_text
                                last_commit_time = now
                                pred_history.clear()
                    else:
                        pred_history.clear()

            await ws.send_json(
                {
                    "hands": hands_xy,
                    "buffer_len": len(seq_buffer),
                    "buffer_max": config.SEQUENCE_LENGTH,
                    "has_hand": has_hand,
                    "top3": top3,
                    "committed_word": committed_word,
                    "inference_ms": round(inf_ms, 1),
                }
            )
            await asyncio.sleep(0)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        traceback.print_exc()
        try:
            await ws.send_json({"error": f"Lỗi xử lý khung hình: {e}"})
        except Exception:
            pass
    finally:
        if detector is not None:
            detector.close()