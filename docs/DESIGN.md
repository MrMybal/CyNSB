# CyNSB design

CyNSB (Cy Neural Soft-Body) is a real-time, engine-agnostic library for **neural subspace
soft bodies**: an offline *bake* turns a Stable Neo-Hookean FEM into a reduced model (a linear
PCA basis, a non-linear residual decoder and a learned non-linear elastic energy), and the runtime
steps every body in a handful of microseconds on the CPU and reconstructs its dense render mesh on
the GPU (Vulkan 1.3/1.4 + Slang).

Everything is clean-room C++20 / Slang under the MIT license, built only on **CyNNL 0.4.0**
(`../CyNNL`, consumed unmodified). There is no Python, PyTorch or CUDA anywhere, and no
dependency on any engine (no Cyphys / Cyveyl types): the public API speaks plain floats, spans and
small value types.

---

## 1. Source tree and CMake targets

```
CyNSB/
├── CMakeLists.txt            options CYNSB_ENABLE_VULKAN, CYNSB_EMBED_SPIRV, CYNSB_BUILD_* ...
├── CMakePresets.json         cpu-release/cpu-debug (Vulkan OFF), vk-release/vk-debug
├── cmake/                    ImportCyNNL.cmake, CyNSBConfig.cmake.in
├── include/cynsb/
│   ├── core/                 math, tet_mesh, neo_hookean, colliders, fem_solver, linalg,
│   │                         model, format, decoder, energy_net, stepper, cpu_session,
│   │                         visual_mesh, obj_export
│   ├── bake/                 scenarios, baker
│   └── vk/                   vk_session (VkNsbSession)
├── src/core/                 cynsb_core      (ALIAS cynsb::core)  - 100 % C++20, zero Vulkan
├── src/bake/                 cynsb_bake      (ALIAS cynsb::bake)  + CLI cynsb-bake
│                             gpu_trainer.cpp only when Vulkan is enabled
├── src/vk/                   cynsb_vk        (ALIAS cynsb::vk)    - Vulkan 1.3/1.4 + Slang
├── shaders/public/cynsb.slang          public Slang module (`import cynsb;`)
├── shaders/kernels/                    cynsb_residual.slang, cynsb_reconstruct.slang, cynsb_normals.slang
├── tests/cpu/                cynsb-tests-cpu    (doctest, headless, CI)
├── tests/vulkan/             cynsb-tests-vulkan (needs a Vulkan device; Lavapipe in CI)
├── bench/                    cynsb-bench (CPU always, GPU part with Vulkan, --dump-meshes)
└── .github/workflows/ci.yml  CPU headless matrix (-DCYNSB_ENABLE_VULKAN=OFF) + Lavapipe job
```

| Target | Depends on | Contents |
|---|---|---|
| `cynsb::core` | `cynnl::core` | maths, meshes, SNH FEM, reduced model, `.cynsb` I/O, CPU decoder / energy / stepper / session, visual mesh embedding, OBJ export |
| `cynsb::bake` | `cynsb::core` (+ `cynsb::vk`, `cynnl::vk_headless` with Vulkan) | FEM scenarios, PCA, reduced stiffness, decoder + energy training (CPU or GPU) |
| `cynsb-bake` | `cynsb::bake` | `--shape ball\|beam\|tire --latent-dim 16\|32 --backend auto\|gpu\|cpu ...` |
| `cynsb::vk` | `cynsb::core`, `cynnl::vk` | `VkNsbSession`: GPU reconstruction of positions + normals (FP16 basis, fused CyNNL residual MLP) |
| `cynsb-tests-cpu` | `cynsb::bake` | every CPU test; the only test binary in the headless CI |
| `cynsb-tests-vulkan` | `cynsb::vk`, `cynsb::bake` | CPU/GPU parity, GPU bake of ball / beam / tire |
| `cynsb-bench` | `cynsb::bake` (+ `cynsb::vk`) | CPU µs/step, FEM comparison, GPU ms/frame, OBJ dumps |

`-DCYNSB_ENABLE_VULKAN=OFF` builds `cynsb::core`, `cynsb::bake`, `cynsb-bake`, `cynsb-tests-cpu`
and the CPU part of `cynsb-bench` with no Vulkan SDK, no `slangc` and no GPU.

---

## 2. Public API (neutral C++20)

All fallible calls return `cynsb::Status` / `cynsb::Result<T>` (aliases of the CyNNL types); no
exceptions cross the API. Vectors are `cynsb::Vec3` (3 floats), rotations `cynsb::Quat`.

```cpp
// ---- assets -------------------------------------------------------------------------------
auto loaded = cynsb::loadModel("ball.cynsb");                // or bake::bake(cfg).model in memory
auto model = std::make_shared<const cynsb::NsbModel>(std::move(loaded).value());

// ---- CPU simulation (any number of bodies, parallel over cynnl::parallelFor) ---------------
cynsb::CpuSessionDesc sd;                                     // stepper settings, maxBodies, parallelBodies
auto session = cynsb::CpuNsbSession::create(model, sd).value();
session.colliders().push_back(cynsb::Collider::plane({0, 1, 0}, 0.0f, 0.6f));
cynsb::BodyDesc bd;
bd.transform.position = {0, 1, 0};  bd.linearVelocity = {0, -2, 0};
cynsb::BodyHandle h = session.addBody(bd).value();

session.applyImpulse(h, vertex, impulse);                    // optional interaction
session.step(1.0f / 60.0f);                                   // all bodies

const cynsb::ReducedState* s = session.state(h);              // rigid frame + q, qdot
session.reconstruct(h, positions, /*withResidual=*/true);     // CPU reference, simulation mesh

// ---- GPU render mesh (cynsb::vk) -----------------------------------------------------------
auto visual = std::make_shared<const cynsb::EmbeddedVisualMesh>(
    cynsb::EmbeddedVisualMesh::create(model, cynsb::makeVisualMesh(*model, 20000)).value());
cynsb::vk::VkNsbSessionDesc vd; vd.maxBodies = 64;
auto gpu = cynsb::vk::VkNsbSession::create(vkContext, queue, commandPool, visual, vd).value();
gpu.setBody(0, s->transform(), s->q);       // per body: COM, rotation, q (host-coherent SSBO)
gpu.recordReconstruct(cmd, bodyCount);      // positions + normals, FP16 basis, inline CyNNL MLP
cynnl::vk::BufferSlice vertices = gpu.positionBuffer(); // float4 per vertex per body, ready to draw
```

Main types:

* `NsbModel` – everything the runtime needs (rest mesh, masses, basis, spectrum, damping,
  networks, contact proxies, bake statistics). Pure data; `validate()` checks every invariant.
* `SubspaceDecoder` – `u = B q + MLP(q̂, X̂)` on the CPU; batches the residual through
  `cynnl::CpuNetwork` with a preallocated workspace (zero allocations per call).
* `EnergyEvaluator` – learned non-linear energy and its exact gradient (forward + reverse pass on
  the EMA weights, zero allocations).
* `NeuralDynamicsStepper` – one body, one step: `step(state, scratch, colliders, forces, dt)`.
* `CpuNsbSession` – a pool of bodies, colliders and per-worker scratch; deterministic: the
  parallel result is bit-identical to the sequential one.
* `FemSolver` – the reference SNH FEM (also usable at runtime as a ground truth).
* `VisualMesh` / `EmbeddedVisualMesh` – a dense render mesh (10k–50k vertices) embedded in the
  tets: its basis is the barycentric interpolation of `B` (precomputed, FP16 on the GPU).

---

## 3. Physics

### 3.1 Stable Neo-Hookean (Smith et al. 2018)

```
Ψ(F) = μ/2 (I_C − 3) − μ (J − 1) + λ/2 (J − 1)²,       I_C = tr(FᵀF), J = det F
P(F) = μ F + (λ (J − 1) − μ) cof F,                    λ = λ_Lamé + μ
```

`Ψ(I) = 0`, `P(I) = 0` (rest-stable), rotation invariant, finite with a restoring force under
inversion. Linearized it is linear elasticity with Lamé `(μ, λ_Lamé)`. Defaults: ball
E = 0.3 MPa, ν = 0.45 (rubber); beam E = 10 MPa, ν = 0.40; tire E = 1.5 MPa, ν = 0.45.

### 3.2 Reference FEM

Linear tets, lumped masses, **implicit (backward) Euler** substeps (8 per 60 Hz frame by default).
Each substep minimizes the incremental potential

```
G(x) = Σ_i m_i / (2h²) |x_i − y_i|² + Σ_t V_t Ψ(F_t(x)) + C(x) + D(x),
y = x_prev + h v + h² (g + f_ext / m)
```

by an **inexact Newton–PCG** solve (4 Newton iterations, ≤ 200 CG iterations, Armijo
backtracking on `G`):

* the Hessian is applied matrix-free and exactly:
  `dP = μ dF + λ (cof F : dF) cof F + (λ (J − 1) − μ) d(cof F)` with `d(cof F)` built from column
  cross products;
* the preconditioner uses the exact 3×3 vertex blocks. For a linear tet `∂F/∂x_i = I ⊗ b` (`b` a
  row of `D_m⁻¹`) and `det(F + d bᵀ)` is affine in `d`, so
  `H_ii = m_i/h² I + Σ_t V_t ( μ |b|² I + λ (cof F b)(cof F b)ᵀ )` is always SPD;
* a direction of negative curvature truncates the CG, so every Newton step is a descent
  direction and inverted elements recover. The rest shape is an exact fixed point.

Contacts with analytic colliders (plane / sphere / box, optionally moving) are part of the
potential: `C` is a one-sided quadratic penalty of stiffness `k_c · m_i / h²` on the signed
distance, and `D` is IPC-style smoothed Coulomb friction (`f0` mollifier of width
`ε = v_f h` on the tangential displacement, normal force lagged once per Newton iteration).
The FEM has no artificial damping: implicit Euler alone dissipates mode `ω` at a rate
`≈ ω² h / 2`, which the bake reproduces in the reduced model (§3.4).

Procedural meshes (Freudenthal 6-tet split of a structured grid):

| shape | vertices | tets | mode | notes |
|---|---|---|---|---|
| ball | 343 | 1296 | free | radius 0.1 m, cube → ball mapping |
| beam | 272 | 864 | anchored | 1 × 0.1 × 0.1 m, clamped at x = 0 |
| tire | 864 | 3456 | anchored | hollow torus R = 0.3, r = 0.1, wall 0.035, rim clamped |

### 3.3 Reduced model

*Body frame.* A free body is described by a rigid frame (centre of mass `c`, rotation `R`, best
fit by polar extraction, Müller 2016) and a local displacement `u`; `x = c + R (X − X_c + u)`.
Anchored bodies (beam, tire) have no rigid frame.

*Linear subspace.* The FEM snapshots `u` (body frame) feed a mass-weighted PCA (randomized
subspace iteration + Rayleigh–Ritz) with the six rigid modes projected out. `B` is
mass-orthonormal (`BᵀMB = I`), so `q = BᵀM u` and the reduced mass is the identity.

*Condensed stiffness.* The reduced stiffness is the **static condensation** of the rest stiffness
`K` of the FEM onto the inertial loads `M B`:

```
S = Bᵀ M K⁻¹ M B,     K_eff = S⁻¹,     U_c = K⁻¹ M B K_eff
```

(`K⁻¹ M B` by block-Jacobi PCG on the rest linearization, a `10⁻⁶·tr(BᵀKB)/d` mass shift for free
bodies whose `K` is singular). `K_eff ≤ BᵀKB` in the Loewner order: the reduced model is never
stiffer than its Galerkin projection, and `U_c` (with `BᵀMU_c = I`) is the displacement field that
statically balances the inertial load of each mode. `K_eff` is diagonalised and the basis rotated
to modal coordinates (eigenvalues `ω²`, ascending; a `10⁻¹²·ω²_max` floor only guards round-off:
on a slender beam `ω²` spans 4–5 decades). `qScale` is the RMS of each coordinate over the
snapshots (used to normalize network inputs).

*Non-linear decoder.* `u(q) = B q + s_r · MLP(q̂, X̂)` with `q̂ = q / qScale` and `X̂` the
normalized rest position; CyNNL network: Composite encoding (Identity on `q̂`, Frequency on `X̂`,
4 octaves), 3 hidden layers of 64, SiLU, 3 outputs. It is trained on the PCA residual of every
snapshot (L2 loss), and `B` is fixed first so `q` stays the exact projection.

*Learned energy (optional).* `E(q) = ½ qᵀ diag(ω²) q + E_nl(q)`,
`E_nl = s_E (N(q̂) − N(0) − ∇N(0)·q̂)`, `N` a scalar CyNNL MLP (2×64, SiLU); subtracting the value
and the gradient at 0 keeps the rest shape an exact equilibrium whatever the training error. The
target is the exact reduced potential of the condensed kinematics, `E_red(q) = E_SNH(X + U_c q)`,
whose force is `U_cᵀ ∇E_SNH`. Its samples are snapshot coordinates, jittered snapshots and
far-field Gaussian states (one third each); the network learns the non-linear part
`U_cᵀ∇E_SNH − ω² q` by Sobolev matching of directional derivatives (`q̂ ± ε v̂`, CyNNL External
loss through `trainStepFromOutputGrad`). The internal force is `−∇E(q)` (exact reverse pass).

The network is kept only if it passes **two gates**: (1) its normalized force error must be below
`0.9 ×` that of the linear model, and (2) replaying training trajectories with the runtime
stepper must lower the mean RMS error against the FEM by at least 5 % (and keep the volume in
[0.5, 1.5]). The non-linear force is integrated explicitly; on stiff, strongly stiffening
kinematics (beam torsion) it can destabilize long rollouts even with a small pointwise error, and
the gate then falls back to the exact quadratic energy of `K_eff`. The default bakes keep the
linear condensed dynamics for the three built-in shapes.

### 3.4 Neural dynamics stepper

Per body and per substep (2 substeps per frame by default):

1. *Rigid part* (free bodies): symplectic Euler of the centre of mass and quaternion integration of
   the angular velocity (world inertia from the rest inertia tensor); gravity and external forces.
2. *Elastic part*: each mode is a damped oscillator `q̈ + (α + β ω²) q̇ + ω² q = f`. The linear part
   is integrated exactly by a cached 2×2 matrix exponential (constant forcing over the substep,
   unconditionally stable at any `ω h`); the non-linear force `−∇E_nl`, gravity in the body frame
   (`Gᵀ Rᵀ g`) and external forces `Bᵀ Rᵀ f` form the forcing term. The bake sets
   `β = β_user + h_FEM` so that the reduced modes lose energy like the implicit-Euler ground truth.
3. *Guards*: energy guard on the predicted modal state (the total reduced energy may not grow
   beyond a tolerance within a contact-free substep), `|q̂|` clamped to the trained range
   (`maxNormalizedQ = 6`), NaN recovery to the last valid state. All counted in `ReducedState`.
4. *Contacts* on the predicted end-of-substep configuration: contact proxies (non-anchored surface
   vertices) within a speculative margin of a collider. Projected Gauss–Seidel at the **position
   level**: the normal impulse removes the predicted gap (or a Baumgarte fraction of an existing
   penetration), friction is clamped to the Coulomb disc on the predicted tangential slip. The
   compliance of a contact couples rigid and modal responses exactly:
   `w = h (1/M + (r×u)·I⁻¹(r×u)) + Σ_k g_k J_k² / h` with `J = B_iᵀ Rᵀ u` and `g_k` the position
   response of mode `k` to a constant force over the substep (from the matrix exponential), so stiff
   modes resist (`g ~ 1/ω²`) and soft modes deform.
5. *Restitution*: a substep is usually longer than the contact time of a stiff body (a few ms), so
   the elastic rebound cannot be resolved by the modes alone. Contacts that approached faster than
   `restitutionSpeed` (0.25 m/s) get a velocity-level Newton restitution on the rigid motion
   (normal velocity ≥ `e ×` approach velocity; Poisson's law on the modes of anchored bodies).
   The coefficient `e` is **calibrated by the bake** on the FEM rollouts (grid search, RMS error
   over the first second): 0.6 for the default rubber ball, whose FEM rebound is ≈ 0.55–0.77.
6. Positions, velocities and the rigid frame are updated.

The cost is O(d²) per substep plus the contacts: 0.4–2 µs for a contact-free body, 20–40 µs with
200 active contact proxies (d = 16, one core).

---

## 4. `.cynsb` file format (version 1)

Little-endian, CRC32 = IEEE 802.3 (`cynnl::crc32`).

```
offset   size  field
0        8     magic "CYNSB\0\r\n"
8        4     formatVersion (= 1, strict equality)
12       4     flags: 1 = DECN present, 2 = ENRG present (must match the sections)
16       4     sectionCount
20       4     headerSize (= 64)
24       8     totalFileSize (= file size, ≤ 2 GiB)
32       4     payloadCrc32  over bytes [64, totalFileSize)
36       4     headerCrc32   over bytes [0, 36)
40       24    reserved (0)
64       32·n  section table: tag[4], flags (0), offset u64, byteSize u64, crc32, reserved (0)
...            section payloads, each starting on a 64-byte boundary, zero padded
```

| tag | contents |
|---|---|
| `META` | shape, mode, latentDim d, vertex / tet / surface / proxy counts, reserved; material (E, ν, ρ); Rayleigh α, β; contact restitution; positionCenter (3), positionScale, residualScale, energyScale, energyAtRest; rest COM (3), total mass, rest inertia (3×3, column-major); bake statistics (rms linear / full mm, max full mm, energy force relative error, linear force relative error, explained variance, snapshot / trajectory counts, decoder / energy steps, GPU backend flag) |
| `MESH` | rest positions (N×3 f32), tets (T×4 u32), surface triangles (S×3 u32), anchored (N u8), pad to 4, lumped masses (N f32), contact proxies (P u32) |
| `BASE` | basis (N×3×d f32, `basis[(i·3 + axis)·d + k]`), ω² (d), qScale (d), gravity moments (d×3) |
| `DECN` | residual decoder: a complete CyNNL `.cynnl` image (`serializeNetwork`) |
| `ENRG` | energy network: a complete CyNNL `.cynnl` image |

Readers reject: wrong magic / version / header size / file size, any CRC mismatch, unknown or
duplicate tags, non-zero reserved fields, misaligned, overlapping or out-of-range sections,
missing `META`/`MESH`/`BASE`, a `flags` mismatch, size mismatches against the `META` counts, and
any model that fails `NsbModel::validate()`. Writes are atomic (`<path>.tmp` then rename).
The format is pure data: `cynsb::core` never includes a Vulkan header.

---

## 5. Bake pipeline (`cynsb::bake`)

```
scenarios ──► FEM trajectories ──► body-frame snapshots ──► PCA (rigid modes removed)
     ──► condensed stiffness K_eff + modal rotation ──► residual decoder training
     ──► energy network training (Sobolev, exact reduced forces) ──► force gate
     ──► restitution calibration ──► rollout gate ──► stats ──► .cynsb
```

* Scenarios per shape (procedural and deterministic): ball drops on planes, spheres and walls
  with spin; beam gravity release, tip loads in three directions, torsion, combined loads; tire
  crushed by a rising plate, rolling on a road, side loads.
* Multi-step regularization: snapshots come from whole trajectories (every frame); the energy is
  trained on jittered and far-field states around them; the restitution and the rollout gate
  replay training trajectories with the runtime stepper and compare them with the FEM
  (`compareRollout`).
* `--backend cpu` trains with `cynnl::CpuNetwork`; `gpu` with CyNNL's Vulkan trainer on a headless
  device; `auto` uses the GPU when one is available and falls back to the CPU.

---

## 6. GPU runtime (`cynsb::vk`)

`VkNsbSession` is non-owning: it receives a `cynnl::vk::VkContext` (built by the engine from its
own `VkInstance`/`VkDevice` through `ExternalVkContext`, or by `cynnl::vk::HeadlessHost` in tools
and tests), a compute queue and a command pool used only for the one-time uploads.

* Per frame and body (host-visible, coherent SSBOs written by `setBody`): `GpuBody` (`float4`
  centre of mass, `float4` quaternion) and `q`, `q̂ = q / qScale` (stride `d` rounded up to even).
* Static data (device local): the visual basis `B_vis` (`Nv × 3 × d`) in **FP16 pairs**
  (round-to-nearest-even on the host), `GpuVertex` (48 B: body-frame rest position, the 4
  simulation vertices of the embedding tet and their barycentric weights), `GpuSimVertex` (16 B:
  normalized network position `X̂`, movable flag), CSR vertex → triangle adjacency and triangles,
  and the residual decoder uploaded into a `cynnl::vk::VkNetwork` (inference only).
* Three passes, one thread per vertex and one dispatch row per body:
  1. `cynsb_residual.slang` (9 storage buffers): the CyNNL decoder evaluated **inline** with
     `cynnlEvalInlineFp16` (Composite Identity(q̂) + Frequency(X̂) encoding, SiLU MLP, EMA
     weights) on the `Ns` **simulation** vertices, scaled by `residualScale`, 0 on anchored
     vertices → `float4` residual per (body, simulation vertex). Skipped when the model has no
     decoder or `VkNsbSessionDesc::residual` is off.
  2. `cynsb_reconstruct.slang` (6 storage buffers): `u = B_v q` with FP16 unpack and FP32
     accumulation, plus `Σ_a w_a r[tet_a]` (the residual interpolated with the tet embedding,
     exactly like `EmbeddedVisualMesh::reconstruct`), then `x = c + R(X̄ + u)`. The MLP cost is
     therefore independent of the render resolution (a 55k-vertex ball evaluates 343 MLPs per
     body, not 55k).
  3. `cynsb_normals.slang` (5 storage buffers): area-weighted vertex normals from the CSR
     adjacency (the CPU algorithm).
* `recordReconstruct` ends with a compute → vertex-input / vertex-shader / compute / transfer
  barrier, so the engine can draw the buffers directly; `reconstruct()` is a one-shot submit with
  GPU timestamps (bench, tests).
* Kernels are compiled by `cynnl_add_slang_shader()` (`-profile spirv_1_6
  -fvk-use-scalar-layout`) and embedded (`CYNSB_EMBED_SPIRV=ON`) or loaded from
  `VkNsbSessionDesc::spirvDirectory`.
* Parity: `EmbeddedVisualMesh::reconstruct` (FP32 CPU) is the reference; on an RTX 3090 the
  maximum GPU − CPU distance is 0.005–0.02 mm for displacements of 20–90 mm (FP16 basis and MLP).
* Cost (RTX 3090, 64 bodies, positions + normals): 0.9 ms at 13.8k vertices, 3.3 ms at 55k with
  the residual decoder (0.45 / 2.5 ms linear only), about 1 ns per vertex and body. The first
  design evaluated the MLP per visual vertex and cost 17–60 ms for the same meshes.

### GPU bake

`--backend gpu` trains the residual decoder with CyNNL's `VkNetwork` on a headless device
(`recordTrainStep`, built-in L2 loss, batches generated on the CPU into host-visible buffers),
then downloads master + EMA weights into the `CpuNetwork` stored in the `.cynsb`. The energy
network (Sobolev directional loss through `trainStepFromOutputGrad`) stays on the CPU. `auto`
picks the GPU when `HeadlessHost` finds a Vulkan 1.3 device with FP16 support.
