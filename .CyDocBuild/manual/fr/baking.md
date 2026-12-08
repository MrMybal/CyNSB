---
id: baking
title: Préparer un modèle
description: Produire un fichier .cynsb et choisir le moteur d’apprentissage et les réglages de qualité.
section: Manuel
parent: overview
order: 2
sourceRevision: 1
previous: build
next: cpu-runtime
---

## Première préparation {#first-bake}

Depuis la racine du dépôt, après une compilation CPU Release :

```sh
./build/cpu-release/cynsb-bake --shape ball --latent-dim 16 --backend cpu --quick --out ball.cynsb --eval
```

Sous Windows, l’exécutable est `build/cpu-release/cynsb-bake.exe`. L’outil affiche la progression, écrit le modèle et, avec `--eval`, indique les erreurs de trajectoire et les rapports de volume face à ses trajectoires FEM. `--quick` réduit le calcul pour un premier essai ; utilisez les réglages normaux pour évaluer la qualité.

## Formes et apprentissage {#options}

| Option | Signification et valeur par défaut |
| --- | --- |
| `--shape ball\|beam\|tire` | Maillage tétraédrique procédural ; défaut `ball` |
| `--latent-dim 16\|32\|48` | Dimensions réduites proposées ; défaut 16 |
| `--backend auto\|gpu\|cpu` | Défaut `auto` ; apprentissage du résidu sur GPU si disponible |
| `--out file.cynsb` | Défaut `<shape>_d<d>.cynsb` |
| `--trajectories N` | Trajectoires FEM ; défaut 8 |
| `--frames N` | Images par trajectoire à 60 Hz ; défaut 300 |
| `--fem-substeps N` | Sous-pas FEM implicites par image ; défaut 8 |
| `--decoder-steps N` | Étapes d’apprentissage du résidu ; défaut 2500 |
| `--energy-steps N` | Étapes d’apprentissage de l’énergie ; défaut 2500 |
| `--seed N` | Graine aléatoire ; défaut 42 |
| `--quick` | 3 trajectoires, 120 images, 300 étapes décodeur/énergie, 256 échantillons d’énergie |
| `--eval` | Compare le modèle réduit à chaque scénario généré |

Placez `--quick` avant les paramètres que vous souhaitez remplacer, car les arguments sont appliqués dans l’ordre. Le moteur GPU demande une compilation avec Vulkan et un périphérique compatible utilisable sans fenêtre. Il entraîne le décodeur résiduel avec `cynnl::vk::VkNetwork` ; l’apprentissage de l’énergie reste sur CPU. `auto` choisit un GPU utilisable ou se rabat sur le CPU.

La balle intégrée est libre ; la poutre est encastrée et le pneu est fixé à sa jante. La structure C++ `bake::BakeConfig` accepte aussi `customMesh`, le remplacement du matériau et des réglages d’apprentissage supplémentaires.

## Contenu appris {#model}

Les instantanés FEM produisent une base PCA orthonormée pour la masse. La condensation statique donne `K_eff = (Bᵀ M K⁻¹ M B)⁻¹` ; une rotation modale la diagonalise. Le décodeur résiduel apprend le déplacement absent de la base linéaire à partir des coordonnées modales normalisées et des positions au repos.

Le réseau d’énergie facultatif est conservé uniquement s’il améliore l’erreur de force normalisée et satisfait un critère sur les trajectoires. Sinon, le modèle utilise son énergie quadratique condensée. La restitution est étalonnée sur les rebonds de référence. Une préparation réussie ne signifie pas que tous les mouvements futurs sont représentés par les trajectoires échantillonnées.

## Enregistrer et évaluer {#assessment}

Conservez le fichier `.cynsb` avec les ressources de l’application. [Chargez-le](doc:cpu-runtime#example) avec `loadModel`, en vérifiant le résultat avant de construire une session. Utilisez les [outils d’évaluation](doc:evaluation) pour comparer de nouvelles charges et de nouveaux maillages à la FEM plutôt que de choisir la qualité d’après la seule erreur d’apprentissage.
