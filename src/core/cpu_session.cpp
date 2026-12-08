// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT

#include "cynsb/core/cpu_session.hpp"

#include <cynnl/core/thread_pool.hpp>

#include <algorithm>

namespace cynsb {

Result<CpuNsbSession> CpuNsbSession::create(std::shared_ptr<const NsbModel> model, const CpuSessionDesc& desc) {
    auto stepper = NeuralDynamicsStepper::create(model, desc.stepper);
    if (!stepper.ok()) {
        return stepper.status();
    }
    auto decoder = SubspaceDecoder::create(model);
    if (!decoder.ok()) {
        return decoder.status();
    }
    CpuNsbSession s;
    s.desc_ = desc;
    s.stepper_ = std::move(stepper).value();
    s.decoder_ = std::move(decoder).value();
    s.tmp_.resize(model->vertexCount());
    return s;
}

void CpuNsbSession::rebuildLiveList() {
    liveHandles_.clear();
    for (uint32_t i = 0; i < bodies_.size(); ++i) {
        if (bodies_[i].alive) {
            liveHandles_.push_back(i);
        }
    }
}

Result<BodyHandle> CpuNsbSession::addBody(const BodyDesc& desc) {
    if (bodyCount() >= desc_.maxBodies) {
        return Status::error(StatusCode::OutOfRange, "CpuNsbSession: maxBodies reached");
    }
    BodyHandle h;
    if (!freeList_.empty()) {
        h = freeList_.back();
        freeList_.pop_back();
    } else {
        h = static_cast<BodyHandle>(bodies_.size());
        bodies_.emplace_back();
    }
    Body& b = bodies_[h];
    b.state = stepper_.makeState(desc.transform, desc.linearVelocity, desc.angularVelocity);
    b.forces.clear();
    b.alive = true;
    rebuildLiveList();
    return h;
}

Result<BodyHandle> CpuNsbSession::addBodyAtRest() {
    BodyDesc d;
    d.transform = stepper_.restPlacement();
    return addBody(d);
}

void CpuNsbSession::removeBody(BodyHandle body) {
    if (!isValid(body)) {
        return;
    }
    bodies_[body].alive = false;
    freeList_.push_back(body);
    rebuildLiveList();
}

bool CpuNsbSession::isValid(BodyHandle body) const noexcept { return body < bodies_.size() && bodies_[body].alive; }

uint32_t CpuNsbSession::bodyCount() const noexcept { return static_cast<uint32_t>(liveHandles_.size()); }

void CpuNsbSession::addVertexForce(BodyHandle body, uint32_t vertex, const Vec3& force) {
    if (isValid(body)) {
        bodies_[body].forces.push_back({vertex, force});
    }
}

void CpuNsbSession::applyImpulse(BodyHandle body, uint32_t vertex, const Vec3& impulse) {
    if (isValid(body)) {
        stepper_.applyImpulse(bodies_[body].state, vertex, impulse);
    }
}

Status CpuNsbSession::step(float dt) {
    if (!(dt >= 0.0f) || !std::isfinite(dt)) {
        return Status::error(StatusCode::InvalidArgument, "CpuNsbSession::step: invalid dt");
    }
    const uint32_t count = bodyCount();
    if (count == 0u) {
        return Status::success();
    }
    const uint32_t workers = desc_.parallelBodies ? std::max(1u, cynnl::parallelWorkerCount(count, 2u)) : 1u;
    while (scratch_.size() < workers) {
        scratch_.push_back(stepper_.makeScratch());
    }
    auto run = [&](uint32_t b, uint32_t e, uint32_t w) {
        StepScratch& sc = scratch_[w];
        for (uint32_t i = b; i < e; ++i) {
            Body& body = bodies_[liveHandles_[i]];
            stepper_.step(body.state, colliders_, body.forces, dt, sc);
            body.forces.clear();
        }
    };
    if (workers > 1u) {
        cynnl::parallelForWorkers(count, workers, run);
    } else {
        run(0u, count, 0u);
    }
    return Status::success();
}

const ReducedState* CpuNsbSession::state(BodyHandle body) const noexcept {
    return isValid(body) ? &bodies_[body].state : nullptr;
}

ReducedState* CpuNsbSession::state(BodyHandle body) noexcept { return isValid(body) ? &bodies_[body].state : nullptr; }

Status CpuNsbSession::reconstruct(BodyHandle body, std::span<Vec3> positions, bool withResidual) {
    if (!isValid(body)) {
        return Status::error(StatusCode::InvalidArgument, "CpuNsbSession: invalid body");
    }
    const ReducedState& s = bodies_[body].state;
    return decoder_.reconstruct(s.transform(), s.q, positions, withResidual);
}

Status CpuNsbSession::reconstructWithNormals(BodyHandle body, std::span<Vec3> positions, std::span<Vec3> normals,
                                             bool withResidual) {
    Status st = reconstruct(body, positions, withResidual);
    if (!st.ok()) {
        return st;
    }
    if (normals.size() < model().vertexCount()) {
        return Status::error(StatusCode::InvalidArgument, "CpuNsbSession: normals span too small");
    }
    computeSurfaceNormals(model().mesh, positions, normals);
    return Status::success();
}

Aabb CpuNsbSession::bounds(BodyHandle body) const {
    if (!isValid(body)) {
        return {};
    }
    const NsbModel& m = model();
    const ReducedState& s = bodies_[body].state;
    const Mat3 r = s.rigid.rotation.toMat3();
    Aabb box;
    bool first = true;
    for (uint32_t v : m.contactProxies) {
        const Vec3 x = s.rigid.position + r * (m.restLocal(v) + (m.mesh.anchored[v] ? Vec3{} : m.linearDisplacement(v, s.q)));
        if (first) {
            box = {x, x};
            first = false;
        } else {
            box.lo = vmin(box.lo, x);
            box.hi = vmax(box.hi, x);
        }
    }
    return box;
}

Result<double> CpuNsbSession::volume(BodyHandle body, bool withResidual) {
    Status st = reconstruct(body, tmp_, withResidual);
    if (!st.ok()) {
        return st;
    }
    return meshVolume(model().mesh, tmp_);
}

} // namespace cynsb
