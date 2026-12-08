---
id: overview
title: CyNSB
description: Préparer un modèle déformable, le simuler sur CPU et reconstruire son maillage visuel.
section: Manuel
order: 0
sourceRevision: 1
next: build
---

## Corps déformables en sous-espace neuronal {#introduction}

CyNSB (Cy Neural Soft-Body) est une bibliothèque C++20 destinée aux développeurs de moteurs. Elle transforme des simulations de référence par éléments finis en un modèle réduit compact. À l’exécution, le CPU fait évoluer les coordonnées modales et un repère rigide ; un module Vulkan facultatif reconstruit un maillage visuel dense.

CyNSB 0.1.0 s’appuie sur CyNNL 0.4.0 pour l’apprentissage et l’inférence. Le projet utilise C++20 et Slang, sans dépendance à Python, PyTorch ou CUDA. Les interfaces publiques emploient des flottants, des spans et des types valeur plutôt que des objets propres à un moteur.

## Choisir un parcours {#workflows}

1. [Compiler les outils](doc:build#cpu) avec le préréglage CPU seul, ou activer Vulkan.
2. [Préparer un modèle](doc:baking#first-bake) à partir des scénarios de balle, poutre ou pneu.
3. [Créer une session CPU](doc:cpu-runtime#example), ajouter des corps et avancer la simulation.
4. [Reconstruire un maillage visuel](doc:gpu-runtime#integration) sur le périphérique Vulkan du moteur si nécessaire.
5. [Évaluer la précision et le coût](doc:evaluation#benchmark) face à la FEM de référence sur votre charge de travail.

## Étapes du traitement {#pipeline}

```diagram
{"type":"flow","title":"Chaîne CyNSB","description":"La simulation hors ligne produit un modèle réutilisable ; la dynamique CPU et la reconstruction GPU facultative le consomment à l’exécution.","nodes":[{"id":"fem","label":"FEM de référence","x":0,"y":0},{"id":"bake","label":"PCA et apprentissage","x":220,"y":0},{"id":"model","label":"Modèle .cynsb","x":440,"y":0},{"id":"cpu","label":"Dynamique CPU","x":440,"y":150},{"id":"gpu","label":"Reconstruction visuelle","x":220,"y":150}],"edges":[{"from":"fem","to":"bake"},{"from":"bake","to":"model"},{"from":"model","to":"cpu"},{"from":"cpu","to":"gpu"}]}
```

La préparation associe une FEM tétraédrique Stable Neo-Hookean, une PCA pondérée par la masse, une raideur condensée statiquement, un décodeur résiduel, une énergie neuronale facultative et un étalonnage de la restitution. À l’exécution, le solveur propage les modes amortis et traite les contacts analytiques avec plans, sphères et boîtes, avec frottement.

## Périmètre {#scope}

Une session partage un modèle immuable entre ses corps. La simulation réduite approche les déformations représentées lors de la préparation. Les déformations éloignées de cet apprentissage, en particulier la forte torsion d’une poutre, peuvent présenter des erreurs importantes même si les protections de stabilité conservent une trajectoire finie. Consultez les [limites et solutions](doc:troubleshooting#accuracy) avant de choisir un modèle pour une application.

Le [format binaire](doc:model-format), l’[API publique](doc:api) et les [licences](doc:licenses) précisent les contrats d’intégration et les conditions de distribution.
