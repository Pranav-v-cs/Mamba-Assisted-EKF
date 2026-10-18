# Noise-covariance scale factors produced by the Mamba mismatch detector and
# consumed by the adaptive ESEKF. A scale of 1.0 means "use nominal noise".
std_msgs/Header header

float64 q_scale        # multiplies the IMU process-noise covariance Q
float64 r_wheel_scale  # multiplies the wheel-odometry measurement covariance
float64 r_gps_scale    # multiplies the GPS measurement covariance

float64 mismatch_score       # aggregate (max over groups) smoothed mismatch
string[] channel_names       # names of the predicted channels
float64[] channel_mismatch   # smoothed normalised squared residual per channel
