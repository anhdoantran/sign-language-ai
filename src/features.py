import numpy as np


def build_features_batch(X: np.ndarray) -> np.ndarray:
    """
    Chuyển (N, T, 126) -> (N, T, 378) HOÀN TOÀN BẤT BIẾN VỊ TRÍ & KHOẢNG CÁCH:
      1. Quỹ đạo tương đối theo tâm cổ tay của cả chuỗi & chuẩn hóa theo cỡ bàn tay (126)
      2. Hình dáng bàn tay nội tại quanh cổ tay từng khung hình (126)
      3. Vận tốc chuyển động chuẩn hóa theo cỡ bàn tay (126)
    """
    N, T, _ = X.shape
    lh = X[:, :, :63].reshape(N, T, 21, 3)
    rh = X[:, :, 63:].reshape(N, T, 21, 3)

    lh_active = np.any(lh != 0.0, axis=(-2, -1))  # (N, T)
    rh_active = np.any(rh != 0.0, axis=(-2, -1))  # (N, T)

    # Độ lớn lòng bàn tay 3D (khớp cổ tay 0 -> gốc ngón giữa 9)
    lh_palm = np.linalg.norm(lh[:, :, 9, :] - lh[:, :, 0, :], axis=-1)
    rh_palm = np.linalg.norm(rh[:, :, 9, :] - rh[:, :, 0, :], axis=-1)

    seq_center = np.zeros((N, 3), dtype=np.float32)
    seq_scale = np.full((N,), 0.1, dtype=np.float32)

    # Tính tâm cổ tay & kích thước tay trung vị cho từng chuỗi
    # (dùng chung cho 2 tay để giữ nguyên vị trí tương đối giữa tay trái và tay phải)
    for n in range(N):
        la, ra = lh_active[n], rh_active[n]
        palms, wrists = [], []
        if np.any(la):
            palms.append(lh_palm[n, la])
            wrists.append(lh[n, la, 0, :])
        if np.any(ra):
            palms.append(rh_palm[n, ra])
            wrists.append(rh[n, ra, 0, :])
        if palms:
            seq_scale[n] = max(float(np.median(np.concatenate(palms))), 0.03)
            seq_center[n] = np.mean(np.concatenate(wrists, axis=0), axis=0)

    c = seq_center[:, None, None, :]
    s = seq_scale[:, None, None, None]
    la_m = lh_active[:, :, None, None]
    ra_m = rh_active[:, :, None, None]

    # 1. Quỹ đạo chuyển động bất biến vị trí ngồi & khoảng cách camera
    lh_traj = np.where(la_m, np.clip((lh - c) / s, -8.0, 8.0), 0.0)
    rh_traj = np.where(ra_m, np.clip((rh - c) / s, -8.0, 8.0), 0.0)

    # 2. Hình dáng ngón tay quanh cổ tay
    lp_safe = np.maximum(lh_palm, 0.02)[:, :, None, None]
    rp_safe = np.maximum(rh_palm, 0.02)[:, :, None, None]
    lh_shape = np.where(la_m, np.clip((lh - lh[:, :, 0:1, :]) / lp_safe, -5.0, 5.0), 0.0)
    rh_shape = np.where(ra_m, np.clip((rh - rh[:, :, 0:1, :]) / rp_safe, -5.0, 5.0), 0.0)

    # 3. Vận tốc chuyển động chuẩn hóa theo cỡ bàn tay
    lh_vel = np.zeros_like(lh_traj, dtype=np.float32)
    rh_vel = np.zeros_like(rh_traj, dtype=np.float32)
    both_l = (lh_active[:, 1:] & lh_active[:, :-1])[:, :, None, None]
    both_r = (rh_active[:, 1:] & rh_active[:, :-1])[:, :, None, None]
    lh_vel[:, 1:] = np.where(both_l, np.clip((lh_traj[:, 1:] - lh_traj[:, :-1]) * 2.0, -5.0, 5.0), 0.0)
    rh_vel[:, 1:] = np.where(both_r, np.clip((rh_traj[:, 1:] - rh_traj[:, :-1]) * 2.0, -5.0, 5.0), 0.0)

    traj_all = np.concatenate([lh_traj.reshape(N, T, 63), rh_traj.reshape(N, T, 63)], axis=-1)
    shape_all = np.concatenate([lh_shape.reshape(N, T, 63), rh_shape.reshape(N, T, 63)], axis=-1)
    vel_all = np.concatenate([lh_vel.reshape(N, T, 63), rh_vel.reshape(N, T, 63)], axis=-1)

    return np.concatenate([traj_all, shape_all, vel_all], axis=-1).astype(np.float32)


def build_features_sequence(seq: np.ndarray) -> np.ndarray:
    """Dùng cho suy luận thời gian thực trên webcam: (T, 126) -> (1, T, 378)."""
    return build_features_batch(seq[np.newaxis, :, :])