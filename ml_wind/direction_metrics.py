"""Comparable angular scoring on a target-only mask (sensor frame)."""
import numpy as np


def direction_errors(target, prediction, threshold=0.1):
    target = np.asarray(target)
    prediction = np.asarray(prediction)
    valid = np.linalg.norm(target, axis=-1) > threshold
    undefined = valid & (np.linalg.norm(prediction, axis=-1) <= threshold)
    truth_angle = np.arctan2(target[..., 1], target[..., 0])
    predicted_angle = np.arctan2(prediction[..., 1], prediction[..., 0])
    error = np.abs((np.rad2deg(predicted_angle-truth_angle)+180.) % 360.-180.)
    # A calm prediction has no direction. Retain the common denominator and
    # assign the declared worst angular loss instead of silently dropping it.
    error = np.where(undefined, 180., error)
    return error, valid, undefined
