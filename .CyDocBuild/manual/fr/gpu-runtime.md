---
id: gpu-runtime
title: Reconstruction visuelle Vulkan
description: Reconstruire positions et normales denses sur le périphérique Vulkan du moteur.
section: Manuel
parent: cpu-runtime
order: 4
sourceRevision: 1
previous: cpu-runtime
next: model-format
---

## Intégration dans un moteur {#integration}

Liez `cynsb::vk` et incluez `<cynsb/vk/vk_session.hpp>`. Exposez le périphérique existant du moteur dans un `VkContext` CyNNL ; CyNSB ne possède et ne détruit ni l’instance, ni le périphérique, ni la file. Conservez ces objets, la file compatible compute et le pool de commandes pendant leur utilisation par la session.

1. Générez un maillage visuel avec `makeVisualMesh(*model, targetVertexCount)` ou fournissez un maillage adapté.
2. Appelez `EmbeddedVisualMesh::create(model, visualMesh)` et vérifiez le résultat.
3. Partagez ce maillage avec `VkNsbSession::create(ctx, queue, pool, mesh, desc)`.
4. Après le pas CPU, transférez `state->transform()` et `state->q` pour chaque corps actif avec `setBody`.
5. Enregistrez `recordReconstruct(cmd, bodyCount)` avant de dessiner à partir de `positionBuffer()` et `normalBuffer()`.

Chaque méthode pouvant échouer renvoie un `Status` ou un `Result` ; vérifiez-le avant d’utiliser ses sorties. Les emplacements GPU sont des indices dans `[0, maxBodies)`, indépendants des identifiants CPU. Maintenez votre propre correspondance CPU vers GPU lors de la suppression de corps.

## Buffers et synchronisation {#buffers}

Les sorties sont des float4 par sommet. Le corps `b` commence au décalage d’octets `b * vertexCount * 16`. La session enregistre une barrière entre le calcul et ses consommateurs après la reconstruction. Le moteur reste responsable des soumissions, de la durée de vie des commandes et de la synchronisation entre images, files et écritures hôte. N’écrasez pas les buffers de corps encore utilisés par le GPU avec `setBody`.

`reconstruct(bodyCount, &milliseconds)` est une soumission synchrone pratique pour les outils. `downloadPositions` et `downloadNormals` rapatrient les données d’un corps de façon synchrone. Privilégiez l’enregistrement dans le graphe de rendu du moteur pour éviter une attente à chaque image.

## Passes de calcul {#passes}

| Passe | Sortie |
| --- | --- |
| `cynsb_residual` | Résidu neuronal aux sommets de simulation via l’évaluation CyNNL FP16 intégrée |
| `cynsb_reconstruct` | Positions denses issues de la base visuelle FP16 et du résidu interpolé |
| `cynsb_normals` | Normales visuelles pondérées par les aires via l’adjacence triangulaire |

Le réseau est évalué aux sommets de simulation : son nombre d’évaluations ne croît donc pas avec la densité du maillage de rendu. `VkNsbSessionDesc::residual=false` sélectionne la reconstruction linéaire ; `normals=false` désactive le recalcul des normales. Les deux sont activés par défaut, avec une capacité de 64 corps. Le module destiné aux shaders est `shaders/public/cynsb.slang` (`import cynsb;`).
