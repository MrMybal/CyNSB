---
id: api
title: Repères de l’API publique
description: Trouver les en-têtes, interfaces et contrats de données de chaque tâche d’intégration.
section: Référence
order: 8
sourceRevision: 1
kind: api
---

## Modèles et fichiers {#models}

`<cynsb/core/model.hpp>` déclare `NsbModel`, ses tableaux, ses réseaux facultatifs et sa validation. `<cynsb/core/format.hpp>` déclare :

```cpp
Result<NsbModel> loadModel(const std::filesystem::path& path);
Status saveModel(const NsbModel& model, const std::filesystem::path& path);
Result<std::vector<uint8_t>> serializeModel(const NsbModel& model);
Result<NsbModel> deserializeModel(std::span<const uint8_t> bytes);
```

Ces déclarations appartiennent à l’espace de noms `cynsb`. Consultez le [format des modèles](doc:model-format) pour les sections et les contrôles de version. `Result<T>::ok()` doit être vrai avant `value()` ; `status()` fournit le code et le message d’erreur.

## Sessions CPU {#sessions}

`<cynsb/core/cpu_session.hpp>` déclare l’interface principale d’exécution :

```cpp
static Result<CpuNsbSession> create(
    std::shared_ptr<const NsbModel> model, const CpuSessionDesc& desc = {});
Result<BodyHandle> addBody(const BodyDesc& desc);
Status step(float dt);
Status reconstruct(BodyHandle body, std::span<Vec3> positions,
                   bool withResidual = true);
```

`dt` est en secondes et le span de sortie demande une entrée par sommet de simulation. `colliders()` expose les colliders analytiques. `state()` renvoie un pointeur vers l’état modal et rigide, ou null pour un corps invalide. Le [guide CPU](doc:cpu-runtime) décrit identifiants et forces.

`<cynsb/core/stepper.hpp>` fournit le niveau inférieur `NeuralDynamicsStepper` et le stockage `StepScratch` possédé par l’appelant. Sa méthode `step` est const et réentrante si chaque appel simultané emploie son propre état et son propre stockage de travail.

## Préparation et maillage visuel {#bake}

`<cynsb/bake/baker.hpp>` expose `bake::BakeConfig`, `bake::bake`, `bake::projectionError` et `bake::compareRollout`. Le résultat partage un modèle et contient les trajectoires et les temps. Ces API nécessitent `cynsb::bake`.

`<cynsb/core/visual_mesh.hpp>` fournit `makeVisualMesh` et `EmbeddedVisualMesh`, qui intègrent les sommets visuels denses dans les tétraèdres de simulation. Utilisez le même maillage intégré pour la reconstruction CPU de référence et la session Vulkan.

## Vulkan et shaders {#vulkan}

`<cynsb/vk/vk_session.hpp>` fournit `cynsb::vk::VkNsbSession`, déplaçable mais non copiable. Sa fonction de création accepte un `cynnl::vk::VkContext` non propriétaire, une file, un pool de commandes et un maillage intégré partagé. `setBody`, `recordReconstruct`, `positionBuffer` et `normalBuffer` forment l’interface par image. Consultez l’[intégration Vulkan](doc:gpu-runtime#integration) pour les durées de vie et la synchronisation.

`shaders/public/cynsb.slang` contient les agencements GPU ; ajoutez son dossier aux chemins d’import Slang et utilisez `import cynsb;`. Les éléments de sortie float4 et les agencements scalaires des buffers doivent correspondre aux déclarations hôte.
