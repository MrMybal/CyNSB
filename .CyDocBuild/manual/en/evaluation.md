---
id: evaluation
title: Accuracy and performance
description: Compare reduced rollouts to FEM and measure CPU and GPU cost.
section: Manual
parent: baking
order: 6
revision: 1
previous: model-format
next: troubleshooting
---

## Run the benchmark {#benchmark}

Build `cynsb-bench` by enabling `CYNSB_BUILD_BENCHMARKS`. A CPU smoke run is:

```sh
./build/cpu-release/cynsb-bench --quick --cpu-only --dump-meshes bench-out
```

The Vulkan build also measures visual reconstruction with GPU timestamps. `--dump-meshes` writes `fem_gt_impact.obj`, `cynsb_impact.obj` and `cynsb_tire_load.obj` for inspecting reference compression, reduced compression and a loaded tire. Run `cynsb-bake --eval` for per-scenario rollout comparisons.

## Reference measurements {#reference}

The following measurements accompany the original implementation: Release, MSVC 19.40, a desktop CPU, NVIDIA RTX 3090 and reduced dimension 16. They describe that setup; rerun the tool for your hardware and models.

Ball: 343 simulation vertices, 1296 tetrahedra, dropped onto a frictional plane. Reduced dynamics use two substeps per 60 Hz frame; FEM uses eight Newton–PCG substeps and costs about 7.5 ms per body per frame.

| Bodies | Mode | µs/frame | µs/body |
| ---: | --- | ---: | ---: |
| 1 | Sequential | 21.4 | 21.4 |
| 16 | Sequential | 336 | 21.0 |
| 16 | Parallel | 84.8 | 5.3 |
| 64 | Sequential | 1379 | 21.5 |
| 64 | Parallel | 150 | 2.3 |

Contacts dominate these timings. A contact-free beam costs 0.4–2 µs per step in that setup. The tire FEM costs about 75 ms per frame, compared with 39–46 µs for the reduced tire.

## Rollout accuracy {#accuracy}

Errors are vertex RMS distances against reference FEM rollouts, in millimetres. Volume values are ratios to rest volume.

| Scenario | Mean error | Maximum error | Reduced volume | Minimum FEM volume |
| --- | ---: | ---: | --- | ---: |
| Tire, 50 mm crush | 0.5 | 1.6 | 0.997–1.000 | 0.998 |
| Tire, random load | 0.6 | 2.0 | 1.000–1.000 | 1.000 |
| Beam released under gravity, 80 mm sag | 2.2 | 5.7 | 1.000–1.024 | 1.000 |
| Ball, 1 m drop, first second | approximately 35 | — | 0.994–1.000 | 0.986 |

Restitution differences shift subsequent impact times, so the ball comparison covers its free fall, first impact and first rebound. Strong beam torsion can reach decimetre errors outside the represented deformation range.

## GPU reconstruction {#gpu}

These are position-plus-normal GPU times. The residual network runs at simulation vertices and is interpolated onto visual vertices.

| Mesh | Visual vertices | Bodies | Residual | ms/frame |
| --- | ---: | ---: | --- | ---: |
| Ball | 13826 | 64 | On | 0.90 |
| Ball | 13826 | 64 | Off | 0.45 |
| Ball | 55298 | 1 | On | 0.32 |
| Ball | 55298 | 64 | On | 3.32 |
| Ball | 55298 | 64 | Off | 2.51 |
| Tire | 36864 | 64 | On | 2.82 |
| Tire | 147456 | 64 | On | 9.20 |
| Tire | 147456 | 64 | Off | 7.79 |

Uploading reduced states cost 1–12 µs per frame in that setup. A single body's cost is strongly affected by dispatch overhead. Evaluate both reconstruction quality and frame latency at the body counts your application uses.
