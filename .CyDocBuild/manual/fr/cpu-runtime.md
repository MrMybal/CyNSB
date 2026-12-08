---
id: cpu-runtime
title: Simulation CPU
description: Charger un modèle, gérer ses corps et avancer leur dynamique réduite.
section: Manuel
parent: overview
order: 3
sourceRevision: 1
previous: baking
next: gpu-runtime
---

## Exemple avec contrôle des erreurs {#example}

Liez `cynsb::core`. Cette fonction charge une ressource, crée un corps au-dessus d’un plan et reconstruit ses sommets de simulation après une image. Elle retourne la première erreur signalée.

```cpp
#include <cynsb/core/cpu_session.hpp>
#include <cynsb/core/format.hpp>
#include <memory>
#include <utility>
#include <vector>

cynsb::Status simulateFrame(const std::filesystem::path& path) {
    auto loaded = cynsb::loadModel(path);
    if (!loaded.ok()) return loaded.status();
    auto model = std::make_shared<const cynsb::NsbModel>(
        std::move(loaded.value()));

    auto created = cynsb::CpuNsbSession::create(model);
    if (!created.ok()) return created.status();
    auto session = std::move(created.value());
    session.colliders().push_back(
        cynsb::Collider::plane({0, 1, 0}, 0.0f, 0.8f));

    cynsb::BodyDesc desc;
    desc.transform.position = {0, 1, 0};
    auto body = session.addBody(desc);
    if (!body.ok()) return body.status();
    auto status = session.step(1.0f / 60.0f);
    if (!status.ok()) return status;

    std::vector<cynsb::Vec3> positions(model->vertexCount());
    return session.reconstruct(body.value(), positions);
}
```

## Propriété et identifiants {#ownership}

`CpuNsbSession` partage un `std::shared_ptr<const NsbModel>` et possède les états modifiables des corps. `CpuSessionDesc::maxBodies` vaut 1024 par défaut. Utilisez `isValid` avant d’agir sur un identifiant conservé ; `removeBody` permet de réutiliser son emplacement. `bodies()` expose les identifiants actifs. Ne conservez pas les pointeurs renvoyés par `state()` au-delà d’opérations susceptibles de modifier le stockage des corps.

`BodyDesc::transform.position` est le centre de masse dans le monde. `addBodyAtRest()` utilise le placement au repos du modèle, utile pour les formes ancrées. Les unités sont celles du SI : mètres, secondes, kilogrammes, newtons et newtons-secondes.

## Travail par image {#step}

Appelez `addVertexForce` pour une force appliquée au prochain `step()` uniquement. `applyImpulse` modifie immédiatement un corps. Par défaut, la session avance les corps en parallèle via CyNNL ; définissez `CpuSessionDesc::parallelBodies=false` pour un traitement séquentiel.

`StepperDesc` utilise par défaut deux sous-pas, huit itérations de contact, une gravité `(0, -9.81, 0)` et une protection énergétique active. Les contacts emploient des plans, sphères et boîtes analytiques ; cette interface ne fournit pas de collision avec un maillage triangulaire arbitraire ni de solveur de collision entre corps déformables.

## Reconstruction et diagnostic {#output}

Prévoyez des spans de `model.vertexCount()` entrées pour `reconstruct` et `reconstructWithNormals`. Ils reçoivent les sommets de simulation dans le monde, et non le maillage visuel dense. `EmbeddedVisualMesh` permet sa reconstruction sur CPU ; la [reconstruction Vulkan](doc:gpu-runtime) fournit des buffers GPU.

`bounds()` renvoie une AABB dans le monde à partir des points de contact linéaires. `volume()` mesure le volume tétraédrique reconstruit. Examinez `ReducedState::contactCount`, `guardActivations` et `recoveries` pour diagnostiquer une trajectoire problématique. Un état fini ne suffit pas à établir la précision physique.
