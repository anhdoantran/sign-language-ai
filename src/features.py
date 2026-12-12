import numpy as np


def _hand_features(hand: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    hand: shape (..., T, 21, 3)
    Trả về:
      - rel: Tọa độ tương đối theo cổ tay & chuẩn hóa theo kích thước lòng bàn tay
      - vel: Vận tốc chuyển động giữa frame t và t-1
    """
    active = np.any(hand != 0.0, axis=(-2, -1), keepdims=True)

    # 1. Hình dáng bàn tay bất biến theo cổ tay (khớp 0) và chiều dài lòng bàn tay (0 -> 9)
    wrist = hand[..., 0:1, :]
    palm_size = np.linalg.norm(
        hand[..., 9:10, :2] - hand[..., 0:1, :2], axis=-1, keepdims=True
    )
    palm_size = np.maximum(palm_size, 1e-2)
    rel = np.clip((hand - wrist) / palm_size, -5.0, 5.0)
    rel = np.where(active, rel, 0.0)

    # 2. Vận tốc chuyển động giữa 2 khung hình liên tiếp
    vel = np.zeros_like(hand, dtype=np.float32)
    both_active = active[..., 1:, :, :] & active[..., :-1, :, :]
    delta = (hand[..., 1:, :, :] - hand[..., :-1, :, :]) * 5.0
    vel[..., 1:, :, :] = np.where(both_active, np.clip(delta, -5.0, 5.0), 0.0)

    return rel.astype(np.float32), vel.astype(np.float32)


def build_features_batch(X: np.ndarray) -> np.ndarray:
    """
    Chuyển (N, T, 126) -> (N, T, 378):
      [Vị trí gốc (126), Hình dáng bất biến cổ tay (126), Vận tốc chuyển động (126)]
    """
    N, T, _ = X.shape
    lh = X[:, :, :63].reshape(N, T, 21, 3)
    rh = X[:, :, 63:].reshape(N, T, 21, 3)

    lh_rel, lh_vel = _hand_features(lh)
    rh_rel, rh_vel = _hand_features(rh)

    rel_all = np.concatenate(
        [lh_rel.reshape(N, T, 63), rh_rel.reshape(N, T, 63)], axis=-1
    )
    vel_all = np.concatenate(
        [lh_vel.reshape(N, T, 63), rh_vel.reshape(N, T, 63)], axis=-1
    )

    return np.concatenate([X, rel_all, vel_all], axis=-1).astype(np.float32)


def build_features_sequence(seq: np.ndarray) -> np.ndarray:
    """Dùng cho suy luận thời gian thực trên webcam: (T, 126) -> (1, T, 378)."""
    return build_features_batch(seq[np.newaxis, :, :])