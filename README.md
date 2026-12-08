<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Manual — open the downloaded HTML</a><br>
      <a href="https://github.com/MrMybal/CyNSB">Repository</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle"><strong>CyNSB</strong><br>Cy Neural Soft-Body</td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.1.0</strong></a><br><strong>SOURCE DISTRIBUTION</strong></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNSB</h1>

Real-time neural subspace soft bodies for engine developers. Bake a compact model from a Stable Neo-Hookean finite-element simulation, advance bodies on the CPU and reconstruct dense visual meshes with optional Vulkan compute passes.

> **0.1.0 · Source distribution**
>
> Requires **CyNNL 0.4.0**, supplied separately. The currently published CyNNL main branch is 0.3.0 and cannot build CyNSB yet. Read the [version notes and known limitations](VERSION.md).

## How it works

| Stage | What runs |
| --- | --- |
| Reference simulation | Linear-tetrahedron Stable Neo-Hookean FEM, implicit Euler, Newton–PCG, contacts and friction |
| Offline bake | Mass-weighted PCA, condensed stiffness, residual decoder, optional neural energy and restitution calibration |
| CPU runtime | Modal dynamics, rigid frame, energy guards and analytic plane/sphere/box contacts |
| GPU reconstruction | FP16 visual basis, inline CyNNL residual evaluation at simulation vertices, interpolation and normals |
| Model asset | Versioned `.cynsb` file with CRC32 checks and atomic writes |

The code uses C++20 and Slang, with CyNNL 0.4.0 for training and inference. It has no Python, PyTorch, CUDA or engine-specific runtime dependency. A CPU-only build needs no Vulkan SDK or GPU. The Vulkan runtime uses an engine-owned context and keeps the engine's instance, device and queue ownership intact.

The [manual](Documentation/Documentation.html#/en/overview) covers baking, CPU sessions, Vulkan integration, the public API and performance measurements. Download the repository and open `Documentation/Documentation.html` in a browser; distribute its entire `DocData/` directory alongside it. GitHub's file viewer does not execute the HTML reader. The original [technical design](docs/DESIGN.md) remains available.

---

## Installation

This repository supplies source code and an offline manual. Build the library and command-line tools using a C++20 compiler, Ninja and CMake 3.25+ for the supplied presets. On Windows, use a Visual Studio developer shell. CyNNL **0.4.0 or later** must be available as a compatible source checkout or installed CMake package.

## Source, build and required libraries

```sh
git clone https://github.com/MrMybal/CyNSB.git
cd CyNSB
```

Place the CyNNL 0.4.0 source tree at `../CyNNL`, or add `-DCYNNL_DIR=/path/to/CyNNL` when configuring. An installed package can be selected with `-DCYNSB_USE_INSTALLED_CYNNL=ON`.

```sh
cmake --preset cpu-release
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release
```

Use `vk-release` or `vk-debug` for Vulkan; these also need a Vulkan loader and `slangc`, resolved by CyNNL. `cpu-debug` selects CPU Debug. Enable `CYNSB_BUILD_BENCHMARKS=ON` to build the benchmark in a CPU preset.

| CMake target | Use |
| --- | --- |
| `cynsb::core` | Models, file I/O, FEM, CPU simulation and visual mesh support |
| `cynsb::bake` | Offline simulation, reduction and training |
| `cynsb::vk` | Optional Vulkan visual reconstruction |
| `cynsb-bake` | Bake `.cynsb` assets from the command line |
| `cynsb-bench` | Optional CPU/GPU timings, rollout comparisons and OBJ export |

### Bake and use a model

```sh
./build/cpu-release/cynsb-bake --shape ball --latent-dim 16 --backend cpu --quick --out ball.cynsb --eval
```

On Windows, use `build/cpu-release/cynsb-bake.exe`. Shapes include `ball`, `beam` and `tire`; `--backend auto|gpu|cpu` selects training. `--quick` is for an initial run. The [bake guide](Documentation/Documentation.html#/en/baking) documents the full settings. The [CPU example](Documentation/Documentation.html#/en/cpu-runtime/example) checks model loading, body creation, stepping and reconstruction errors. Link `cynsb::core` and include `<cynsb/core/cpu_session.hpp>` to integrate it.

The [evaluation guide](Documentation/Documentation.html#/en/evaluation) retains the original CPU, accuracy and RTX 3090 GPU measurements, including workload and limits. Rerun `cynsb-bench` for your hardware and deformation range.

---

## License

CyNSB uses the [MIT license](LICENSE).

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL) | [MIT](Documentation/DocData/assets/licenses/CyNNL.txt) | Required training/inference and optional Vulkan backend; compatible sources supplied separately |
| [doctest](https://github.com/doctest/doctest) | [MIT](Documentation/DocData/assets/licenses/doctest.txt) | Tests only |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [MIT / Apache-2.0 notices](https://github.com/KhronosGroup/Vulkan-Headers/tree/main/LICENSES) | Optional Vulkan build headers through CyNNL |
| [volk](https://github.com/zeux/volk) | [MIT](Documentation/DocData/assets/licenses/volk.txt) | Optional Vulkan loader through CyNNL |
| [Slang](https://github.com/shader-slang/slang) | [License and component notices](https://github.com/shader-slang/slang/blob/master/LICENSE) | Build-time shader compiler, unused by CPU-only builds |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Documentation generation and distributed reader |
| [marked](https://github.com/markedjs/marked), [Prism](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | [MIT notices](Documentation/DocData/assets/licenses/THIRD-PARTY.txt) | Documentation compilation, highlighting and bundling |

Retain the complete notices distributed with dependencies and their separately licensed components. This table is an index of their roles and terms.

## References

- [English manual — open the downloaded HTML](Documentation/Documentation.html#/en/overview)
- [Technical design](docs/DESIGN.md) · [Version notes](VERSION.md)
- [Source repository](https://github.com/MrMybal/CyNSB) · [Issue tracker](https://github.com/MrMybal/CyNSB/issues)

<details>
<summary><strong>AI Usage</strong></summary>

- [Primary integration guide and API map](DocAI.md)
- [Reader routes and documentation contracts](Documentation/DocAI.md)

</details>
