"""Joint 21-bin reconstruction for development only; preserve causal inputs separately."""
import numpy as np


def reconstructDevelopmentTrajectory(encoderObserved, target, targetMask, *, partition):
    """Interpolate across the forecast boundary, using screened observations only.

    Interior gaps are linear; leading/trailing gaps use nearest observations.
    Entirely unsupervised rows remain NaN. No Test reconstruction is allowed.
    Masks distinguish imputed points, edge fills and encoder points using decoder
    observations. Original observations are preserved exactly.
    """
    if partition not in ('train', 'validation'):
        raise ValueError('Joint reconstruction is restricted to development.')
    x = np.asarray(encoderObserved, dtype=np.float32)
    y = np.asarray(target, dtype=np.float32)
    m = np.asarray(targetMask)
    if x.ndim != 2 or x.shape[1] != 9 or y.shape != (len(x), 12) or m.shape != y.shape or m.dtype != np.bool_:
        raise ValueError('Invalid trajectory or mask dimensions.')
    if not np.array_equal(m, np.isfinite(y)) or not np.isnan(y[~m]).all():
        raise ValueError('Decoder mask mismatch.')
    if np.isinf(x).any() or (np.isfinite(x).sum(axis=1) < 2).any():
        raise ValueError('Invalid observed encoder.')
    values = np.concatenate((x, y), axis=1)
    valid = np.isfinite(values)
    if ((values[valid] < np.float32(.05)) | (values[valid] > 1)).any():
        raise ValueError('Invalid screened NDVI.')
    eligible = m.any(axis=1)
    positions = np.arange(21, dtype=np.int32)[None, :]
    left = np.maximum.accumulate(np.where(valid, positions, -1), axis=1)
    right = np.minimum.accumulate(np.where(valid, positions, 21)[:, ::-1], axis=1)[:, ::-1]
    leading = ~valid & (left == -1) & eligible[:, None]
    trailing = ~valid & (right == 21) & eligible[:, None]
    crossBoundary = ~valid[:, :9] & (right[:, :9] >= 9) & (right[:, :9] < 21) & eligible[:, None]
    leftSafe = np.where(left == -1, right, left)
    rightSafe = np.where(right == 21, leftSafe, right)
    lv = np.take_along_axis(values, leftSafe, axis=1)
    rv = np.take_along_axis(values, rightSafe, axis=1)
    fraction = np.divide(positions-leftSafe, rightSafe-leftSafe, out=np.zeros_like(values), where=rightSafe!=leftSafe)
    z = (lv + fraction*(rv-lv)).astype(np.float32)
    z[valid] = values[valid]
    z[~eligible] = np.nan
    filled = ~valid & eligible[:, None]
    return dict(ndviEncoderJoint=z[:, :9], targetReconstructed=z[:, 9:],
                encoderJointMask=filled[:, :9], targetReconstructedMask=filled[:, 9:],
                isTargetLeadingFill=leading[:, 9:], isTargetTrailingFill=trailing[:, 9:],
                encoderCrossBoundaryMask=crossBoundary, jointLeadingMask=leading, jointTrailingMask=trailing)
