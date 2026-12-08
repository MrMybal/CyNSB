# CyNSB — Cy Neural Soft-Body

Real-time **neural subspace soft bodies** for any engine. An offline bake turns a Stable
Neo-Hookean FEM into a small reduced model; at run time each body steps in a few microseconds on
the CPU and its dense render mesh (10k–150k vertices) is rebuilt on the GPU in three small compute passes.

* 100 % C++20 + Slang, Vulkan 1.3/1.4, MIT, clean room.
* Built only on **CyNNL 0.4.0** (`../CyNNL`, unmodified): CPU training / inference, `VkNetwork`
  GPU training and `cynnlEvalInline` inline MLP evaluation in shaders.
* No Python, PyTorch or CUDA. No engine dependency: the API speaks floats, spans and small value
  types.
* Headless CPU-only build (`-DCYNSB_ENABLE_VULKAN=OFF`): no Vulkan SDK, no `slangc`, no GPU.

The full design (physics, file format, GPU layouts) is in [docs/DESIGN.md](docs/DESIGN.md).

## How it works

| Stage | What runs | Details |
|---|---|---|
| Ground truth | Stable Neo-Hookean FEM (Smith 2018), linear tets, implicit Euler | Newton–PCG with the exact SNH Hessian, penalty contacts, IPC-style smoothed friction |
| Bake | PCA → condensed stiffness → residual decoder → energy network → calibration | `Δx = B q + MLP(q̂, X̂)`, `K_eff = (BᵀMK⁻¹MB)⁻¹`, restitution fitted on FEM rebounds, rollout gates |
| CPU runtime | `NeuralDynamicsStepper` / `CpuNsbSession` | Exact modal propagation, energy guard, analytic plane / sphere / box contacts projected by `Bᵀ`, Coulomb friction |
| GPU runtime | `cynsb::vk::VkNsbSession` | FP16 visual basis, CyNNL decoder evaluated inline on the simulation vertices and interpolated, normals |
| Assets | `.cynsb` | Versioned, sectioned, CRC32-checked, atomic writes |

## Build

The CyNNL 0.4.0 sources must sit next to the repository (`../CyNNL`), or be passed with
`-DCYNNL_DIR=...` (`-DCYNSB_USE_INSTALLED_CYNNL=ON` uses an installed package instead).

```powershell
cmake --preset cpu-release
```

```powershell
cmake --build --preset cpu-release --parallel
```

```powershell
ctest --preset cpu-release
```

The Vulkan presets (`vk-release`, `vk-debug`) also build `cynsb_vk`, `cynsb-tests-vulkan` and the
GPU part of `cynsb-bench`; they need a Vulkan loader and `slangc` (located by CyNNL's
`cynnl_resolve_slangc()`).

| Target | Contents |
|---|---|
| `cynsb::core` | maths, meshes, SNH FEM, reduced model, `.cynsb` I/O, CPU decoder / energy / stepper / session, visual meshes, OBJ export |
| `cynsb::bake` + `cynsb-bake` | scenarios, PCA, condensed stiffness, decoder / energy training on the CPU or the GPU |
| `cynsb::vk` | `VkNsbSession`, `shaders/public/cynsb.slang`, `cynsb_residual / cynsb_reconstruct / cynsb_normals.slang` |
| `cynsb-tests-cpu`, `cynsb-tests-vulkan` | doctest suites (the Vulkan suite skips itself without a device) |
| `cynsb-bench` | CPU µs/step vs FEM, rollout accuracy, GPU ms/frame, `--dump-meshes` |

## Baking a model

```powershell
.\build\cpu-release\cynsb-bake.exe --shape tire --latent-dim 16 --backend auto --out tire.cynsb
```

`--shape ball|beam|tire`, `--latent-dim 16|32|48`, `--backend auto|gpu|cpu` (the residual decoder
trains on the GPU with CyNNL's `VkNetwork` when available), `--trajectories`, `--frames`,
`--fem-substeps`, `--decoder-steps`, `--energy-steps`, `--quick`, `--eval` (replays every
scenario against the FEM). A default bake takes about a minute on a desktop CPU.

## Using it

```cpp
#include <cynsb/core/cpu_session.hpp>
#include <cynsb/core/format.hpp>

auto model = std::make_shared<const cynsb::NsbModel>(cynsb::loadModel("tire.cynsb").value());
auto session = cynsb::CpuNsbSession::create(model).value();
session.colliders().push_back(cynsb::Collider::plane({0, 1, 0}, 0.0f, 0.8f));

cynsb::BodyDesc bd;
bd.transform.position = {0.0f, 1.0f, 0.0f};
cynsb::BodyHandle body = session.addBody(bd).value();

(void)session.step(1.0f / 60.0f);                   // every body, parallel over cynnl::parallelFor
const cynsb::ReducedState* s = session.state(body); // rigid frame + q (d floats)
std::vector<cynsb::Vec3> positions(model->vertexCount());
session.reconstruct(body, positions);              // CPU positions of the simulation mesh

// GPU render mesh (cynsb::vk): one dispatch per frame for all bodies.
auto visual = std::make_shared<const cynsb::EmbeddedVisualMesh>(
    cynsb::EmbeddedVisualMesh::create(model, cynsb::makeVisualMesh(*model, 20000)).value());
auto gpu = cynsb::vk::VkNsbSession::create(vkContext, queue, pool, visual, {}).value();
gpu.setBody(0, s->transform(), s->q);
gpu.recordReconstruct(cmd, 1);                      // positions + normals, float4 per vertex
```

`VkNsbSession` never creates or destroys the instance, device or queue: the engine wraps its own
device in a `cynnl::vk::VkContext` (`ExternalVkContext`).

## Results

Measured with `cynsb-bench` (Release, MSVC 19.40, one desktop CPU, NVIDIA RTX 3090), d = 16.

### CPU: reduced stepper vs full FEM

Ball (343 vertices, 1296 tets) dropped on a plane with friction, 2 substeps per 60 Hz frame,
against one frame of the reference implicit FEM (8 Newton–PCG substeps):

| Bodies | Mode | µs / frame | µs / body | Speed-up vs FEM (7.5 ms / body) |
|---:|---|---:|---:|---:|
| 1 | serial | 21.4 | 21.4 | 350× |
| 16 | serial | 336 | 21.0 | 356× |
| 16 | parallel | 84.8 | 5.3 | 1 410× |
| 64 | serial | 1 379 | 21.5 | 347× |
| 64 | parallel | 150 | 2.3 | 3 200× |

The cost is dominated by contacts (~200 active proxies at impact); a contact-free body (the
cantilever beam) steps in 0.4–2 µs. The tire FEM costs 75 ms per frame, the reduced tire 39–46 µs.

### Accuracy vs FEM

Vertex RMS error against the FEM over whole rollouts that were not used to pick any threshold:

| Scenario | Mean | Max | Volume (reduced) | Volume (FEM min) |
|---|---:|---:|---|---:|
| tire under a 50 mm crush (`tire_load`) | 0.5 mm | 1.6 mm | [0.997, 1.000] | 0.998 |
| tire, random load (`tire_random_1`) | 0.6 mm | 2.0 mm | [1.000, 1.000] | 1.000 |
| beam released under gravity (80 mm sag) | 2.2 mm | 5.7 mm | [1.000, 1.024] | 1.000 |
| ball, 1 m drop, first second | ≈ 35 mm | | [0.994, 1.000] | 0.986 |

Bounces are chaotic: a few percent of restitution shifts every later impact, so the ball is
measured over its free fall, first impact and first rebound. Large beam torsion (several radians)
is outside what a linear basis plus residual can represent: errors there reach decimetres and the
bake's validation gates keep the model stable rather than accurate.

### GPU: render-mesh reconstruction

Positions + normals of the render mesh, GPU time from timestamps, all bodies in one dispatch per
pass. `inline` evaluates the residual decoder (FP16, CyNNL inline evaluation) on the simulation
vertices and interpolates it; `off` is the FP16 linear basis alone.

| Mesh | Vertices | Bodies | Residual | ms / frame | ns / vertex / body |
|---|---:|---:|---|---:|---:|
| ball | 13 826 | 64 | inline | 0.90 | 1.02 |
| ball | 13 826 | 64 | off | 0.45 | 0.51 |
| ball | 55 298 | 1 | inline | 0.32 | 5.7 |
| ball | 55 298 | 64 | inline | 3.32 | 0.94 |
| ball | 55 298 | 64 | off | 2.51 | 0.71 |
| tire | 36 864 | 64 | inline | 2.82 | 1.20 |
| tire | 147 456 | 64 | inline | 9.20 | 0.98 |
| tire | 147 456 | 64 | off | 7.79 | 0.83 |

Uploading the reduced states costs 1–12 µs per frame. A single body is dominated by launch
latency (0.02–0.4 ms); 64 bodies at 10k–50k vertices fit in 1–3.5 ms.

`--dump-meshes <dir>` writes `fem_gt_impact.obj` (FEM ball at its maximum compression),
`cynsb_impact.obj` (reduced ball, same frame) and `cynsb_tire_load.obj` (reduced tire under load).

## Tests

* `cynsb-tests-cpu` (24 cases): CRC32 and `.cynsb` robustness, SNH rest stability, rotation
  invariance and finite-difference gradients, FEM rest drift / impact volume / beam sag / tire
  crush, condensed stiffness ≤ Galerkin stiffness, CPU bake convergence, 300-frame stability,
  reduced vs FEM rollouts, bit-exact round trip, parallel == sequential, visual mesh embedding.
* `cynsb-tests-vulkan`: CPU/GPU reconstruction parity (10k and 50k vertices, several bodies,
  odd `d`), GPU bake of ball / beam / tire with mm errors and volumes, GPU vs CPU reconstruction
  of a GPU-trained model.
* CI (`.github/workflows/ci.yml`): CPU headless matrix (Ubuntu / Windows, Release / Debug, Vulkan
  OFF) and a Vulkan job on Mesa Lavapipe with validation layers.

## License

MIT — see [LICENSE](LICENSE).
