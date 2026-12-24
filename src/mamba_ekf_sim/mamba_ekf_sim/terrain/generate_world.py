import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

SDF_TEMPLATE = """<?xml version="1.0" ?>
<sdf version="1.9">
  <world name="default">
    <physics name="default" type="dart">
      <max_step_size>0.002</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"/>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <plugin filename="gz-sim-navsat-system" name="gz::sim::systems::NavSat"/>
    <gui fullscreen="false"/>
    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model>
      <latitude_deg>{lat}</latitude_deg>
      <longitude_deg>{lon}</longitude_deg>
      <elevation>0</elevation>
    </spherical_coordinates>
    <light name="sun" type="directional">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 50 0 0 0</pose>
      <diffuse>0.8 0.8 0.8 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <direction>-0.5 0.1 -0.9</direction>
    </light>
    <model name="terrain">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry>
            <heightmap>
              <uri>{heightmap}</uri>
              <size>{size} {size} {amplitude}</size>
              <pos>{center} {center} 0</pos>
            </heightmap>
          </geometry>
          <surface>
            <friction>
              <ode>
                <mu>{mu}</mu>
                <mu2>{mu}</mu2>
              </ode>
            </friction>
          </surface>
        </collision>
        <visual name="visual">
          <!-- textured mesh of the same heightmap: renders with every engine
               (the ogre GUI draws heightmap visuals black) -->
          <geometry>
            <mesh>
              <uri>{visual_mesh}</uri>
            </mesh>
          </geometry>
        </visual>
      </link>
    </model>
{slip_models}  </world>
</sdf>
"""

SLIP_TEMPLATE = """    <model name="slip_zone_{index}">
      <static>true</static>
      <pose>{x} {y} {z} 0 0 {yaw}</pose>
      <link name="link">
        <collision name="collision">
          <geometry>
            <box>
              <size>{sx} {sy} 0.02</size>
            </box>
          </geometry>
          <surface>
            <friction>
              <ode>
                <mu>{slip_mu}</mu>
                <mu2>{slip_mu}</mu2>
              </ode>
            </friction>
          </surface>
        </collision>
        <visual name="visual">
          <geometry>
            <box>
              <size>{sx} {sy} 0.02</size>
            </box>
          </geometry>
          <material>
            <ambient>0.6 0.5 0.2 1</ambient>
            <diffuse>0.6 0.5 0.2 1</diffuse>
          </material>
        </visual>
      </link>
    </model>
"""


def fractal_heightmap(resolution, roughness_beta, rng):
    freq = np.fft.fftfreq(resolution)
    fx, fy = np.meshgrid(freq, freq)
    k = np.sqrt(fx**2 + fy**2)
    k[0, 0] = 1.0
    spectrum = (rng.normal(size=(resolution, resolution))
                + 1j * rng.normal(size=(resolution, resolution))) / k**roughness_beta
    field = np.real(np.fft.ifft2(spectrum))
    field -= field.min()
    return field / field.max()


def write_ground_texture(out, resolution=512):
    """Tileable grass/dirt texture shared by every world in ``out`` (visual only).

    Uses its own generator so the terrain drawn for a seed does not change.
    """
    rng = np.random.default_rng(0)
    coarse = fractal_heightmap(resolution, 2.0, rng)[..., None]   # FFT noise tiles
    fine = fractal_heightmap(resolution, 1.0, rng)[..., None]
    grass, dirt = np.array([0.30, 0.45, 0.18]), np.array([0.45, 0.36, 0.22])
    mix = np.clip((coarse - 0.35) * 3.0, 0.0, 1.0)
    rgb = (grass * (1 - mix) + dirt * mix) * (0.75 + 0.5 * fine)
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(out / "ground_diffuse.png")


def write_visual_mesh(out, name, height, size, amplitude, texture_size, step=2):
    """OBJ (+ MTL) of the heightmap surface, every ``step``-th sample, UVs tiling the
    ground texture every ``texture_size`` metres. Image row 0 is the north (+y) edge,
    as Gazebo places heightmaps."""
    h = height[::step, ::step] * amplitude
    n = h.shape[0]
    xs = np.linspace(-size / 2, size / 2, n)
    x, y = np.meshgrid(xs, xs[::-1])                 # row 0 -> +y
    dzdy, dzdx = np.gradient(h, -xs[1] + xs[0], xs[1] - xs[0])
    normals = np.stack([-dzdx, -dzdy, np.ones_like(h)], -1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    idx = np.arange(n * n).reshape(n, n) + 1         # OBJ indices start at 1
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
    faces = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3),     # CCW from above
                            np.stack([a, c, d], -1).reshape(-1, 3)])
    fmt = lambda arr, tag, f: "\n".join(tag + " " + " ".join(f % v for v in row) for row in arr)
    lines = [f"mtllib {name}.mtl", "usemtl ground",
             fmt(np.stack([x, y, h], -1).reshape(-1, 3), "v", "%.3f"),
             fmt(np.stack([x, y], -1).reshape(-1, 2) / texture_size, "vt", "%.4f"),
             fmt(normals.reshape(-1, 3), "vn", "%.4f"),
             "\n".join(f"f {i}/{i}/{i} {j}/{j}/{j} {k}/{k}/{k}" for i, j, k in faces)]
    (out / f"{name}.obj").write_text("\n".join(lines) + "\n")
    (out / f"{name}.mtl").write_text("newmtl ground\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\n"
                                     "map_Kd ground_diffuse.png\n")


def height_at(params_path, x, y):
    params = json.loads(Path(params_path).read_text())
    size, res, amp = params["size_m"], params["resolution"], params["amplitude_m"]
    image = Image.open(Path(params_path).with_suffix(".png"))
    row = int(round((size / 2 - y) / size * (res - 1)))     # row 0 is the +y edge
    col = int(round((x + size / 2) / size * (res - 1)))
    row = min(max(row, 0), res - 1)
    col = min(max(col, 0), res - 1)
    return float(image.getpixel((col, row))) / 65535 * amp


def generate(args):
    rng = np.random.default_rng(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = f"terrain_{args.seed}"

    height = fractal_heightmap(args.resolution, args.roughness_beta, rng)
    image = Image.fromarray((height * 65535).astype(np.uint16))
    image.save(out / f"{name}.png")

    slip_zones = []
    for _ in range(args.num_slip_zones):
        # keep the spawn point (origin) off the ice: a robot starting on a zone never leaves it
        while True:
            x, y = rng.uniform(-args.size / 2 + args.zone_size, args.size / 2 - args.zone_size,
                               size=2)
            if np.hypot(x, y) >= args.spawn_clearance + args.zone_size:
                break
        yaw = float(rng.uniform(0, np.pi))
        row = int(round((args.size / 2 - y) / args.size * (args.resolution - 1)))  # row 0: +y
        col = int(round((x + args.size / 2) / args.size * (args.resolution - 1)))
        ground = float(height[row, col] * args.amplitude)
        slip_zones.append({
            "x": float(x),
            "y": float(y),
            "z": ground + 0.011,
            "yaw": yaw,
            "size": args.zone_size,
            "mu": args.slip_mu,
        })

    slip_models = "".join(
        SLIP_TEMPLATE.format(
            index=i, x=z["x"], y=z["y"], z=z["z"], yaw=z["yaw"],
            sx=z["size"], sy=z["size"] / 2, slip_mu=z["mu"],
        )
        for i, z in enumerate(slip_zones)
    )

    sdf = SDF_TEMPLATE.format(
        seed=args.seed,
        lat=args.latitude,
        lon=args.longitude,
        heightmap=f"{name}.png",
        visual_mesh=f"{name}_visual.obj",
        size=args.size,
        amplitude=args.amplitude,
        center=0,
        mu=args.mu,
        slip_models=slip_models,
    )
    (out / f"{name}.sdf").write_text(sdf)
    write_ground_texture(out)
    write_visual_mesh(out, f"{name}_visual", height, args.size, args.amplitude, args.texture_size)

    params = {
        "seed": args.seed,
        "size_m": args.size,
        "resolution": args.resolution,
        "amplitude_m": args.amplitude,
        "roughness_beta": args.roughness_beta,
        "mu": args.mu,
        "latitude_deg": args.latitude,
        "longitude_deg": args.longitude,
        "slip_zones": slip_zones,
        "preset": getattr(args, "preset", None),
    }
    (out / f"{name}.json").write_text(json.dumps(params, indent=2))
    print(f"Wrote {out / (name + '.sdf')}")


# Field-condition presets: defaults for the flags below (explicit flags still win).
# Friction is Coulomb mu only; "mud" pairs low-friction zones with the speed-dependent
# mud_slip odometry disturbance (config/scenarios/mud.yaml) for the soil behaviour that
# friction cannot produce.
PRESETS = {
    "dry":   {"amplitude": 2.0, "roughness_beta": 3.0, "mu": 1.0, "num_slip_zones": 0},
    "wet":   {"amplitude": 3.0, "roughness_beta": 2.5, "mu": 0.6, "num_slip_zones": 6,
              "zone_size": 10.0, "slip_mu": 0.2},
    "rough": {"amplitude": 6.0, "roughness_beta": 2.0, "mu": 0.9, "num_slip_zones": 0},
    "mud":   {"amplitude": 3.0, "roughness_beta": 2.5, "mu": 0.7, "num_slip_zones": 6,
              "zone_size": 12.0, "slip_mu": 0.08},
}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate a seeded procedural terrain world for Gazebo.")
    parser.add_argument("--preset", choices=sorted(PRESETS),
                        help="field condition: sets defaults for the terrain and friction flags")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", default="worlds")
    parser.add_argument("--size", type=float, default=100.0, help="terrain edge length (m)")
    parser.add_argument("--resolution", type=int, default=513, help="heightmap pixels per side (2^n + 1 recommended)")
    parser.add_argument("--amplitude", type=float, default=4.0, help="max elevation (m)")
    parser.add_argument("--roughness-beta", type=float, default=2.5,
                        help="spectral falloff: higher is smoother, lower is rougher")
    parser.add_argument("--mu", type=float, default=0.9, help="base ground friction")
    parser.add_argument("--num-slip-zones", type=int, default=3)
    parser.add_argument("--zone-size", type=float, default=8.0, help="slip zone edge length (m)")
    parser.add_argument("--slip-mu", type=float, default=0.05, help="friction inside slip zones")
    parser.add_argument("--spawn-clearance", type=float, default=5.0,
                        help="min distance (m) from the origin spawn point to a slip zone's edge")
    parser.add_argument("--texture-size", type=float, default=5.0,
                        help="ground texture tile edge (m)")
    parser.add_argument("--latitude", type=float, default=12.9716)
    parser.add_argument("--longitude", type=float, default=77.5946)
    known, _ = parser.parse_known_args(argv)
    if known.preset:
        parser.set_defaults(**PRESETS[known.preset])
    generate(parser.parse_args(argv))


if __name__ == "__main__":
    main()
