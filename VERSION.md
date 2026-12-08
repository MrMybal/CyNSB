# CyNSB 0.1.0

## Availability

Source distribution. The version is declared by the root CMake project. No Alpha, Beta or Stable maturity designation is established for this version, and this repository does not supply a prebuilt CyNSB package.

CyNNL 0.4.0 or a compatible later source tree/package is required separately. The currently published CyNNL main branch is 0.3.0; a fresh checkout of that branch is insufficient. The GitHub build jobs need the compatible dependency to become available before they can succeed.

## Included capabilities

- Stable Neo-Hookean tetrahedral FEM reference, implicit integration and analytic contacts.
- Offline PCA reduction, condensed stiffness, residual decoder training, optional neural energy and restitution calibration.
- CPU reduced-body sessions with forces, impulses, reconstruction and bounds.
- Optional Vulkan/Slang dense visual reconstruction, FP16 basis and inline CyNNL decoder evaluation.
- Version-1 `.cynsb` model format with CRC32 validation and atomic saves.
- Bake CLI, CPU/Vulkan suites, benchmark and OBJ export.
- English and French offline manual using CyDoc **0.2.0**, with matching README editions.

## Known limitations

- Reduced models approximate the deformation range represented by their basis and training trajectories. Strong beam torsion can produce decimetre errors.
- Bounce timing is sensitive to restitution; long ball-rollout comparisons can diverge after later impacts.
- The contact interface exposes analytic planes, spheres and boxes; it does not implement arbitrary triangle-mesh collision or body-to-body contacts.
- Increasing visual vertex count does not increase physical model dimension. GPU reconstruction requires a compatible Vulkan device and build toolchain.
- The optional energy network may be rejected by the bake's acceptance gates in favor of quadratic condensed dynamics.

No separate confirmed-bug list is maintained in this file. See the [issue tracker](https://github.com/MrMybal/CyNSB/issues) for reports and the [manual](Documentation/Documentation.html#/en/troubleshooting) for diagnosis.
