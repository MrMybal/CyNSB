// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT

#include "cynsb/core/stepper.hpp"

#include <algorithm>
#include <cmath>

namespace cynsb {

namespace {

void tangentBasis(const Vec3& n, Vec3& t1, Vec3& t2) noexcept {
    const Vec3 a = std::fabs(n.x) < 0.9f ? Vec3{1.0f, 0.0f, 0.0f} : Vec3{0.0f, 1.0f, 0.0f};
    t1 = normalizeOr(cross(a, n), Vec3{0.0f, 0.0f, 1.0f});
    t2 = cross(n, t1);
}

bool finiteState(const ReducedState& s) noexcept {
    auto f3 = [](const Vec3& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); };
    if (!f3(s.rigid.position) || !f3(s.rigid.linearVelocity) || !f3(s.rigid.angularVelocity) ||
        !std::isfinite(s.rigid.rotation.w) || !std::isfinite(s.rigid.rotation.x) ||
        !std::isfinite(s.rigid.rotation.y) || !std::isfinite(s.rigid.rotation.z)) {
        return false;
    }
    for (size_t k = 0; k < s.q.size(); ++k) {
        if (!std::isfinite(s.q[k]) || !std::isfinite(s.qdot[k])) {
            return false;
        }
    }
    return true;
}

} // namespace

Result<NeuralDynamicsStepper> NeuralDynamicsStepper::create(std::shared_ptr<const NsbModel> model,
                                                            const StepperDesc& desc) {
    if (!model) {
        return Status::error(StatusCode::InvalidArgument, "NeuralDynamicsStepper: null model");
    }
    if (Status st = model->validate(); !st.ok()) {
        return st;
    }
    if (desc.substeps == 0u) {
        return Status::error(StatusCode::InvalidArgument, "NeuralDynamicsStepper: substeps must be >= 1");
    }
    NeuralDynamicsStepper s;
    s.desc_ = desc;
    s.energy_ = EnergyEvaluator(*model);
    s.invMass_ = model->totalMass > 0.0f ? 1.0f / model->totalMass : 0.0f;
    if (!inverse(model->restInertia, s.invInertiaBody_, 1e-20f)) {
        s.invInertiaBody_ = Mat3::zero();
    }
    for (uint32_t v : model->contactProxies) {
        if (model->mesh.anchored[v] == 0u) {
            s.proxies_.push_back(v);
        }
    }
    s.model_ = std::move(model);
    return s;
}

ReducedState NeuralDynamicsStepper::makeState(const BodyTransform& xf, const Vec3& linearVelocity,
                                              const Vec3& angularVelocity) const {
    ReducedState s;
    s.rigid.position = xf.position;
    s.rigid.rotation = xf.rotation.normalized();
    if (model_->mode == BodyMode::Free) {
        s.rigid.linearVelocity = linearVelocity;
        s.rigid.angularVelocity = angularVelocity;
    }
    s.q.assign(model_->latentDim, 0.0f);
    s.qdot.assign(model_->latentDim, 0.0f);
    return s;
}

StepScratch NeuralDynamicsStepper::makeScratch() const {
    StepScratch sc;
    const uint32_t d = model_->latentDim;
    for (auto* v : {&sc.p00, &sc.p01, &sc.p10, &sc.p11, &sc.gq, &sc.gv, &sc.fq, &sc.grad, &sc.qStar, &sc.qdStar,
                    &sc.modalImpulse, &sc.modalResponse}) {
        v->assign(d, 0.0f);
    }
    sc.contacts.reserve(desc_.maxContacts);
    sc.jac.assign(static_cast<size_t>(desc_.maxContacts) * 3u * d, 0.0f);
    return sc;
}

void NeuralDynamicsStepper::preparePropagator(float h, StepScratch& sc) const {
    if (sc.cachedH == h) {
        return;
    }
    const NsbModel& m = *model_;
    for (uint32_t k = 0; k < m.latentDim; ++k) {
        const double w2 = std::max(0.0, static_cast<double>(m.omega2[k]));
        const double c = static_cast<double>(m.damping.alpha) + static_cast<double>(m.damping.beta) * w2;
        const double hh = h;
        // exp(A h), A = [[0, 1], [-w2, -c]] = e^{-c h / 2} (C I + S M), M = A + c/2 I.
        const double disc = 0.25 * c * c - w2;
        double cc = 1.0, ss = hh;
        if (disc > 1e-12) {
            const double s = std::sqrt(disc);
            cc = std::cosh(s * hh);
            ss = std::sinh(s * hh) / s;
        } else if (disc < -1e-12) {
            const double s = std::sqrt(-disc);
            cc = std::cos(s * hh);
            ss = std::sin(s * hh) / s;
        }
        const double e = std::exp(-0.5 * c * hh);
        const double a00 = e * (cc + ss * 0.5 * c);
        const double a01 = e * ss;
        const double a10 = e * (-ss * w2);
        const double a11 = e * (cc - ss * 0.5 * c);
        double g0 = 0.0, g1 = 0.0;
        if (w2 * hh * hh > 1e-6) {
            // Constant force f: equilibrium shift q_eq = f / w2.
            g0 = (1.0 - a00) / w2;
            g1 = -a10 / w2;
        } else if (c * hh > 1e-6) {
            const double ech = std::exp(-c * hh);
            g1 = (1.0 - ech) / c;
            g0 = (hh - g1) / c;
        } else {
            g0 = 0.5 * hh * hh;
            g1 = hh;
        }
        sc.p00[k] = static_cast<float>(a00);
        sc.p01[k] = static_cast<float>(a01);
        sc.p10[k] = static_cast<float>(a10);
        sc.p11[k] = static_cast<float>(a11);
        sc.gq[k] = static_cast<float>(g0);
        sc.gv[k] = static_cast<float>(g1);
    }
    sc.cachedH = h;
}

Vec3 NeuralDynamicsStepper::bodyPoint(uint32_t vertex, std::span<const float> q) const noexcept {
    return model_->restLocal(vertex) + model_->linearDisplacement(vertex, q);
}

void NeuralDynamicsStepper::step(ReducedState& state, std::span<const Collider> colliders,
                                 std::span<const VertexForce> forces, float dt, StepScratch& scratch) const {
    state.contactCount = 0;
    if (!(dt > 0.0f)) {
        return;
    }
    if (scratch.fq.size() != model_->latentDim) {
        scratch = makeScratch();
    }
    const float h = dt / static_cast<float>(desc_.substeps);
    preparePropagator(h, scratch);
    for (uint32_t s = 0; s < desc_.substeps; ++s) {
        substep(state, colliders, forces, h, scratch);
    }
    if (!finiteState(state)) {
        // Never propagate NaN/Inf to the host: back to rest at the last finite rigid placement.
        ++state.recoveries;
        std::fill(state.q.begin(), state.q.end(), 0.0f);
        std::fill(state.qdot.begin(), state.qdot.end(), 0.0f);
        state.rigid.linearVelocity = {};
        state.rigid.angularVelocity = {};
        if (!std::isfinite(state.rigid.position.x + state.rigid.position.y + state.rigid.position.z)) {
            state.rigid.position = model_->restCom;
        }
        state.rigid.rotation = state.rigid.rotation.normalized();
    }
}

void NeuralDynamicsStepper::substep(ReducedState& s, std::span<const Collider> colliders,
                                    std::span<const VertexForce> forces, float h, StepScratch& sc) const {
    const NsbModel& m = *model_;
    const uint32_t d = m.latentDim;
    const bool free = m.mode == BodyMode::Free;
    RigidState& rb = s.rigid;
    const Mat3 rot = rb.rotation.toMat3();
    const Mat3 rotT = transpose(rot);
    const Mat3 invIw = rot * invInertiaBody_ * rotT;

    // 1. External forces.
    const Vec3 gBody = rotT * desc_.gravity;
    float* fq = sc.fq.data();
    for (uint32_t k = 0; k < d; ++k) {
        const float* gm = m.gravityMoments.data() + static_cast<size_t>(k) * 3u;
        fq[k] = gm[0] * gBody.x + gm[1] * gBody.y + gm[2] * gBody.z;
    }
    Vec3 fTotal{}, torque{};
    for (const VertexForce& vf : forces) {
        if (vf.vertex >= m.vertexCount() || m.mesh.anchored[vf.vertex] != 0u) {
            continue;
        }
        m.accumulateVertexVector(vf.vertex, rotT * vf.force, sc.fq);
        if (free) {
            fTotal += vf.force;
            torque += cross(rot * bodyPoint(vf.vertex, s.q), vf.force);
        }
    }
    if (free) {
        rb.linearVelocity += (desc_.gravity + fTotal * invMass_) * h;
        rb.angularVelocity += (invIw * torque) * h;
    }

    // 2. Neural elastic force (conservative).
    const float enl0 = energy_.evaluate(s.q, sc.grad);
    double h0 = enl0;
    for (uint32_t k = 0; k < d; ++k) {
        h0 += 0.5 * (static_cast<double>(s.qdot[k]) * s.qdot[k] + static_cast<double>(m.omega2[k]) * s.q[k] * s.q[k]);
    }

    // 3. Exact modal propagation with constant forcing.
    double wExt = 0.0;
    for (uint32_t k = 0; k < d; ++k) {
        const float f = fq[k] - sc.grad[k];
        const float q0 = s.q[k], v0 = s.qdot[k];
        sc.qStar[k] = sc.p00[k] * q0 + sc.p01[k] * v0 + sc.gq[k] * f;
        sc.qdStar[k] = sc.p10[k] * q0 + sc.p11[k] * v0 + sc.gv[k] * f;
        wExt += static_cast<double>(fq[k]) * (sc.qStar[k] - q0);
    }
    if (desc_.energyGuard && energy_.valid()) {
        const float enl1 = energy_.evaluate(sc.qStar, sc.grad);
        double t1 = 0.0, v1 = enl1;
        for (uint32_t k = 0; k < d; ++k) {
            t1 += 0.5 * static_cast<double>(sc.qdStar[k]) * sc.qdStar[k];
            v1 += 0.5 * static_cast<double>(m.omega2[k]) * sc.qStar[k] * sc.qStar[k];
        }
        const double allowed = h0 + wExt + desc_.energyGuardTolerance * (std::fabs(h0) + 1e-9);
        if (t1 + v1 > allowed && t1 > 0.0) {
            const double target = std::max(0.0, allowed - v1);
            const float scale = static_cast<float>(std::sqrt(target / t1));
            for (uint32_t k = 0; k < d; ++k) {
                sc.qdStar[k] *= scale;
            }
            ++s.guardActivations;
        }
    }
    clampToTrainedRange(sc.qStar, sc.qdStar);

    // 4. Contacts on the predicted end-of-substep configuration.
    const Quat rotPred = free ? rb.rotation.integrated(rb.angularVelocity, h) : rb.rotation;
    const Mat3 rp = rotPred.toMat3();
    const Mat3 rpT = transpose(rp);
    const Vec3 posPred = free ? rb.position + rb.linearVelocity * h : rb.position;
    const float invH = 1.0f / h;
    sc.contacts.clear();
    if (!colliders.empty()) {
        for (uint32_t p : proxies_) {
            if (sc.contacts.size() >= desc_.maxContacts) {
                break;
            }
            const Vec3 r = rp * bodyPoint(p, sc.qStar);
            const Vec3 xPred = posPred + r;
            for (const Collider& c : colliders) {
                const ColliderQuery cq = queryCollider(c, xPred);
                // The collider moves by v_c h during the substep.
                const float dEnd = cq.distance - dot(c.velocity, cq.normal) * h;
                if (dEnd >= desc_.contactMargin) {
                    continue;
                }
                if (sc.contacts.size() >= desc_.maxContacts) {
                    break;
                }
                const Vec3 x0 = rb.position + rot * bodyPoint(p, s.q);
                const float d0 = queryCollider(c, x0).distance;
                StepScratch::Contact ct;
                ct.proxy = p;
                ct.normal = cq.normal;
                tangentBasis(cq.normal, ct.t1, ct.t2);
                ct.r = r;
                ct.friction = c.friction;
                // Allowed end distance: 0, or (1 - beta) of a penetration that already exists.
                const float allowed = d0 < 0.0f ? (1.0f - desc_.contactBaumgarte) * d0 : 0.0f;
                ct.gap = dEnd - allowed;
                ct.slip = (xPred - x0) - c.velocity * h;
                ct.approach = dot(ct.slip, cq.normal) * invH;
                float* jn = sc.jac.data() + sc.contacts.size() * 3u * d;
                float* jt1 = jn + d;
                float* jt2 = jt1 + d;
                m.projectVertexVector(p, rpT * ct.normal, std::span<float>(jn, d));
                m.projectVertexVector(p, rpT * ct.t1, std::span<float>(jt1, d));
                m.projectVertexVector(p, rpT * ct.t2, std::span<float>(jt2, d));
                // Position response per unit impulse along u: h (1/M + (r x u) I^-1 (r x u)) + sum gq J^2 / h.
                auto compliance = [&](const Vec3& u, const float* j) {
                    double w = 0.0;
                    for (uint32_t i = 0; i < d; ++i) {
                        w += static_cast<double>(sc.gq[i]) * j[i] * j[i];
                    }
                    w *= invH;
                    if (free) {
                        const Vec3 ru = cross(r, u);
                        w += h * (invMass_ + dot(ru, invIw * ru));
                    }
                    return static_cast<float>(w);
                };
                ct.wn = compliance(ct.normal, jn);
                ct.wt1 = compliance(ct.t1, jt1);
                ct.wt2 = compliance(ct.t2, jt2);
                if (ct.wn > 1e-20f) {
                    sc.contacts.push_back(ct);
                }
            }
        }
    }
    s.contactCount += static_cast<uint32_t>(sc.contacts.size());
    Vec3 dV{}, dW{};
    std::fill(sc.modalImpulse.begin(), sc.modalImpulse.end(), 0.0f);
    std::fill(sc.modalResponse.begin(), sc.modalResponse.end(), 0.0f); // gq * P / h
    auto displacement = [&](const StepScratch::Contact& ct, const Vec3& u, const float* j) {
        float e = 0.0f;
        for (uint32_t i = 0; i < d; ++i) {
            e += j[i] * sc.modalResponse[i];
        }
        return e + (free ? dot(u, (dV + cross(dW, ct.r)) * h) : 0.0f);
    };
    auto apply = [&](const StepScratch::Contact& ct, const Vec3& u, const float* j, float dl) {
        if (dl == 0.0f) {
            return;
        }
        for (uint32_t i = 0; i < d; ++i) {
            sc.modalImpulse[i] += j[i] * dl;
            sc.modalResponse[i] += sc.gq[i] * j[i] * dl * invH;
        }
        if (free) {
            dV += u * (dl * invMass_);
            dW += invIw * cross(ct.r, u) * dl;
        }
    };
    for (uint32_t it = 0; it < desc_.contactIterations && !sc.contacts.empty(); ++it) {
        for (size_t ci = 0; ci < sc.contacts.size(); ++ci) {
            StepScratch::Contact& ct = sc.contacts[ci];
            const float* jn = sc.jac.data() + ci * 3u * d;
            const float* jt1 = jn + d;
            const float* jt2 = jt1 + d;
            const float c = ct.gap + displacement(ct, ct.normal, jn);
            const float lnNew = std::max(0.0f, ct.ln - c / ct.wn);
            apply(ct, ct.normal, jn, lnNew - ct.ln);
            ct.ln = lnNew;
            if (ct.friction > 0.0f && ct.wt1 > 1e-20f && ct.wt2 > 1e-20f) {
                const float s1 = dot(ct.slip, ct.t1) + displacement(ct, ct.t1, jt1);
                const float s2 = dot(ct.slip, ct.t2) + displacement(ct, ct.t2, jt2);
                float a = ct.lt1 - s1 / ct.wt1;
                float b = ct.lt2 - s2 / ct.wt2;
                const float maxT = ct.friction * ct.ln;
                const float lt = std::sqrt(a * a + b * b);
                if (lt > maxT) {
                    const float k = lt > 0.0f ? maxT / lt : 0.0f;
                    a *= k;
                    b *= k;
                }
                apply(ct, ct.t1, jt1, a - ct.lt1);
                apply(ct, ct.t2, jt2, b - ct.lt2);
                ct.lt1 = a;
                ct.lt2 = b;
            }
        }
    }

    // Restitution of fast contacts (Newton's law on the rigid motion: the normal velocity of each
    // contact that approached faster than restitutionSpeed becomes at least -e x its approach
    // velocity; Poisson's law, e x the compression impulse, on the modes of anchored bodies). The
    // positions already satisfy the contacts: only the velocities change.
    const float restitution = desc_.restitution >= 0.0f ? desc_.restitution : m.contactRestitution;
    Vec3 dVr{}, dWr{};
    if (restitution > 0.0f && !sc.contacts.empty()) {
        if (free) {
            for (uint32_t it = 0; it < desc_.contactIterations; ++it) {
                for (StepScratch::Contact& ct : sc.contacts) {
                    if (ct.ln <= 0.0f || ct.approach > -desc_.restitutionSpeed) {
                        continue;
                    }
                    const Vec3 rn = cross(ct.r, ct.normal);
                    const Vec3 wv = invIw * rn;
                    const float kn = invMass_ + dot(rn, wv);
                    const Vec3 vel = rb.linearVelocity + dV + dVr + cross(rb.angularVelocity + dW + dWr, ct.r);
                    const float target = -restitution * ct.approach;
                    const float lrNew = std::max(0.0f, ct.lr + (target - dot(vel, ct.normal)) / kn);
                    const float dl = lrNew - ct.lr;
                    ct.lr = lrNew;
                    dVr += ct.normal * (dl * invMass_);
                    dWr += wv * dl;
                }
            }
        } else {
            for (size_t ci = 0; ci < sc.contacts.size(); ++ci) {
                const StepScratch::Contact& ct = sc.contacts[ci];
                if (ct.ln <= 0.0f || ct.approach > -desc_.restitutionSpeed) {
                    continue;
                }
                const float* jn = sc.jac.data() + ci * 3u * d;
                for (uint32_t i = 0; i < d; ++i) {
                    sc.modalImpulse[i] += jn[i] * restitution * ct.ln;
                }
            }
        }
    }

    // 5. Positions and velocities (contact impulses act as constant forces over the substep).
    for (uint32_t k = 0; k < d; ++k) {
        s.q[k] = sc.qStar[k] + sc.modalResponse[k];
        s.qdot[k] = sc.qdStar[k] + sc.gv[k] * sc.modalImpulse[k] * invH;
    }
    clampToTrainedRange(s.q, s.qdot);
    if (free) {
        rb.linearVelocity += dV;
        rb.angularVelocity += dW;
        rb.position += rb.linearVelocity * h;
        rb.rotation = rb.rotation.integrated(rb.angularVelocity, h);
        rb.linearVelocity += dVr;
        rb.angularVelocity += dWr;
    }
}

void NeuralDynamicsStepper::clampToTrainedRange(std::span<float> q, std::span<float> qdot) const noexcept {
    const NsbModel& m = *model_;
    for (uint32_t k = 0; k < m.latentDim; ++k) {
        const float lim = desc_.maxNormalizedQ * m.qScale[k];
        if (q[k] > lim) {
            q[k] = lim;
            qdot[k] = std::min(qdot[k], 0.0f);
        } else if (q[k] < -lim) {
            q[k] = -lim;
            qdot[k] = std::max(qdot[k], 0.0f);
        }
    }
}

void NeuralDynamicsStepper::applyImpulse(ReducedState& state, uint32_t vertex, const Vec3& impulse) const {
    const NsbModel& m = *model_;
    if (vertex >= m.vertexCount() || m.mesh.anchored[vertex] != 0u) {
        return;
    }
    const Mat3 rot = state.rigid.rotation.toMat3();
    const Mat3 rotT = transpose(rot);
    m.accumulateVertexVector(vertex, rotT * impulse, state.qdot);
    if (m.mode == BodyMode::Free) {
        const Mat3 invIw = rot * invInertiaBody_ * rotT;
        state.rigid.linearVelocity += impulse * invMass_;
        state.rigid.angularVelocity += invIw * cross(rot * bodyPoint(vertex, state.q), impulse);
    }
}

ReducedEnergy NeuralDynamicsStepper::energy(const ReducedState& s) const {
    const NsbModel& m = *model_;
    ReducedEnergy e;
    std::vector<float> grad(m.latentDim);
    e.nonlinearElastic = energy_.evaluate(s.q, grad);
    const Mat3 rot = s.rigid.rotation.toMat3();
    const Vec3 gBody = transpose(rot) * desc_.gravity;
    for (uint32_t k = 0; k < m.latentDim; ++k) {
        e.modalKinetic += 0.5 * static_cast<double>(s.qdot[k]) * s.qdot[k];
        e.linearElastic += 0.5 * static_cast<double>(m.omega2[k]) * s.q[k] * s.q[k];
        const float* gm = m.gravityMoments.data() + static_cast<size_t>(k) * 3u;
        e.gravitational -= static_cast<double>(gm[0] * gBody.x + gm[1] * gBody.y + gm[2] * gBody.z) * s.q[k];
    }
    if (m.mode == BodyMode::Free) {
        const Vec3d v(s.rigid.linearVelocity);
        const Vec3d w(s.rigid.angularVelocity);
        const Mat3d iw = Mat3d(rot) * Mat3d(m.restInertia) * transpose(Mat3d(rot));
        e.rigidKinetic = 0.5 * m.totalMass * dot(v, v) + 0.5 * dot(w, iw * w);
        e.gravitational -= static_cast<double>(m.totalMass) * dot(Vec3d(desc_.gravity), Vec3d(s.rigid.position));
    }
    return e;
}

} // namespace cynsb
