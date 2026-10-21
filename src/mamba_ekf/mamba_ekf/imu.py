"""Reduce a 3D IMU reading to the planar filter's inputs (yaw rate, forward accel).

The simulated terrain is not flat: on a slope of pitch theta the accelerometer's
x axis picks up g * sin(theta) of gravity (1.7 m/s^2 at 10 deg), which the planar
ESEKF would otherwise integrate as forward acceleration. With the IMU's attitude
estimate the gravity component is removed and the body rates are converted to the
heading rate:

    a_fwd   = f_x - g * R[2, 0]                       (R: body -> world)
    yaw_dot = (w_y sin(roll) + w_z cos(roll)) / cos(pitch)

Every consumer of IMU data (estimator, Mamba node, bag converter) goes through
this function so training and runtime see the same signals.
"""

import numpy as np

GRAVITY = 9.80665


def has_orientation(q, orientation_covariance=None) -> bool:
    """sensor_msgs/Imu marks a missing attitude with covariance[0] == -1."""
    if orientation_covariance is not None and orientation_covariance[0] == -1.0:
        return False
    return q.x ** 2 + q.y ** 2 + q.z ** 2 + q.w ** 2 > 0.5


def planar_imu(q, gyro, accel, compensate: bool = True,
               gravity: float = GRAVITY) -> tuple[float, float]:
    """(yaw rate, forward acceleration) from quaternion ``q`` (x, y, z, w attributes),
    body angular velocity ``gyro`` and specific force ``accel`` (x, y, z attributes).
    With ``compensate`` false, or no usable attitude, returns the raw (w_z, f_x)."""
    if not compensate or q is None:
        return float(gyro.z), float(accel.x)
    x, y, z, w = q.x, q.y, q.z, q.w
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    r20 = 2.0 * (x * z - w * y)                                  # = -sin(pitch)
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    cos_pitch = max(np.sqrt(max(0.0, 1.0 - r20 * r20)), 1e-3)
    yaw_rate = (gyro.y * np.sin(roll) + gyro.z * np.cos(roll)) / cos_pitch
    return float(yaw_rate), float(accel.x - gravity * r20)


def planar_imu_msg(msg, compensate: bool = True) -> tuple[float, float]:
    """``planar_imu`` for a sensor_msgs/Imu message."""
    q = msg.orientation if has_orientation(msg.orientation,
                                           msg.orientation_covariance) else None
    return planar_imu(q, msg.angular_velocity, msg.linear_acceleration, compensate)
