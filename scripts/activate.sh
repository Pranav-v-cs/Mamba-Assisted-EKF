# Sourced by pixi on activation: overlay this environment's colcon workspace.
# Each pixi environment builds into its own build/<env> and install/<env>.
_ws_setup="$PIXI_PROJECT_ROOT/install/$PIXI_ENVIRONMENT_NAME/local_setup.sh"
if [ -f "$_ws_setup" ]; then
  . "$_ws_setup"
fi
unset _ws_setup
