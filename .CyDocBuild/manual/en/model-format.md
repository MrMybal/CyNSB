---
id: model-format
title: Models and binary format
description: Understand .cynsb validation, sections and the reduced model's data layout.
section: Reference
parent: api
order: 5
revision: 1
previous: gpu-runtime
next: evaluation
---

## Read and write models {#io}

Include `<cynsb/core/format.hpp>`. `loadModel(path)` and `deserializeModel(bytes)` return `Result<NsbModel>`. `saveModel(model, path)` returns `Status`; `serializeModel(model)` returns a byte vector result. Always inspect the result before accessing its value. Saving uses a temporary file followed by rename.

## Format version 1 {#layout}

The library version is 0.1.0; the binary format version is separately defined as `kCynsbFormatVersion = 1`. Files are little-endian. The maximum accepted file size is `1 << 31` bytes.

| Region | Layout |
| --- | --- |
| Header | 64 bytes; magic `CYNSB\0\r\n`, format version, flags, counts, size and CRC32 values |
| Section table | 32 bytes per entry: FourCC tag, flags, offset, size, CRC32 and reserved field |
| Section payloads | 64-byte-aligned data, each protected by CRC32 |

| Tag | Content |
| --- | --- |
| `META` | Shape, body mode, dimensions, material, damping, scales and bake statistics |
| `MESH` | Rest positions, tetrahedra, surface, anchors, masses and contact proxies |
| `BASE` | Basis, modal stiffness, coordinate scales and gravity moments |
| `DECN` | Optional residual decoder, stored as a CyNNL image |
| `ENRG` | Optional nonlinear energy network, stored as a CyNNL image |

Readers require exact format-version equality and reject unknown or duplicate tags, misaligned or overlapping sections and invalid checksums. CRC32 detects corruption; it is not an authenticity signature.

## Reduced data {#reduced-data}

`NsbModel` owns the tetrahedral mesh, a basis with layout `(vertex * 3 + axis) * latentDim + mode`, modal stiffness `omega2`, normalization `qScale`, damping and optional networks. `validate()` checks dimensions and finiteness. `computeMassProperties()` derives mass data from the mesh and material. Refresh the energy-at-rest data when replacing a network through the public mutation interface.

Free bodies use a centre-of-mass rigid frame; anchored bodies use the world frame. Reconstruction is `x = c + R * (Xbar + B*q + residual)`. The default runtime accepts up to 48 reduced coordinates; `kMinLatentDim` is 4. The CLI advertises 16, 32 and 48 as common choices.
