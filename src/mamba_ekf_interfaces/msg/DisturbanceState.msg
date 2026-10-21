# Disturbances currently injected by disturbance_injector (ground-truth labels
# for evaluation). Empty when the robot is operating nominally.
std_msgs/Header header

float64 scenario_time   # seconds since the scenario started
string[] active         # names of the active disturbance events
string[] types          # their disturbance types (see mamba_ekf.disturbances)
