---
id: evaluation
title: Précision et performances
description: Comparer les trajectoires réduites à la FEM et mesurer le coût CPU et GPU.
section: Manuel
parent: baking
order: 6
sourceRevision: 1
previous: model-format
next: troubleshooting
---

## Lancer les mesures {#benchmark}

Compilez `cynsb-bench` en activant `CYNSB_BUILD_BENCHMARKS`. Un essai CPU rapide se lance ainsi :

```sh
./build/cpu-release/cynsb-bench --quick --cpu-only --dump-meshes bench-out
```

La compilation Vulkan mesure aussi la reconstruction visuelle par horodatages GPU. `--dump-meshes` produit `fem_gt_impact.obj`, `cynsb_impact.obj` et `cynsb_tire_load.obj` pour examiner la compression de référence, la compression réduite et un pneu chargé. Lancez `cynsb-bake --eval` pour comparer les trajectoires de chaque scénario.

## Mesures de référence {#reference}

Les mesures suivantes accompagnent l’implémentation initiale : Release, MSVC 19.40, un CPU de bureau, une NVIDIA RTX 3090 et une dimension réduite de 16. Elles décrivent cette configuration ; relancez l’outil pour votre matériel et vos modèles.

Balle : 343 sommets de simulation, 1296 tétraèdres, chute sur un plan avec frottement. La dynamique réduite utilise deux sous-pas par image à 60 Hz ; la FEM utilise huit sous-pas Newton–PCG et coûte environ 7,5 ms par corps et par image.

| Corps | Mode | µs/image | µs/corps |
| ---: | --- | ---: | ---: |
| 1 | Séquentiel | 21,4 | 21,4 |
| 16 | Séquentiel | 336 | 21,0 |
| 16 | Parallèle | 84,8 | 5,3 |
| 64 | Séquentiel | 1379 | 21,5 |
| 64 | Parallèle | 150 | 2,3 |

Les contacts dominent ces temps. Une poutre sans contact coûte 0,4 à 2 µs par pas dans cette configuration. La FEM du pneu coûte environ 75 ms par image, contre 39 à 46 µs pour le pneu réduit.

## Précision des trajectoires {#accuracy}

Les erreurs sont des distances RMS des sommets face aux trajectoires FEM de référence, en millimètres. Les volumes sont des rapports au volume au repos.

| Scénario | Erreur moyenne | Erreur maximale | Volume réduit | Volume FEM minimal |
| --- | ---: | ---: | --- | ---: |
| Pneu, écrasement de 50 mm | 0,5 | 1,6 | 0,997–1,000 | 0,998 |
| Pneu, charge aléatoire | 0,6 | 2,0 | 1,000–1,000 | 1,000 |
| Poutre relâchée sous gravité, flèche de 80 mm | 2,2 | 5,7 | 1,000–1,024 | 1,000 |
| Balle, chute de 1 m, première seconde | environ 35 | — | 0,994–1,000 | 0,986 |

Les différences de restitution décalent les impacts suivants ; la comparaison de la balle couvre donc la chute libre, le premier impact et le premier rebond. Une forte torsion de la poutre peut atteindre des erreurs décimétriques hors du domaine de déformation représenté.

## Reconstruction GPU {#gpu}

Ces temps GPU comprennent positions et normales. Le réseau résiduel s’exécute aux sommets de simulation et son résultat est interpolé vers les sommets visuels.

| Maillage | Sommets visuels | Corps | Résidu | ms/image |
| --- | ---: | ---: | --- | ---: |
| Balle | 13826 | 64 | Actif | 0,90 |
| Balle | 13826 | 64 | Inactif | 0,45 |
| Balle | 55298 | 1 | Actif | 0,32 |
| Balle | 55298 | 64 | Actif | 3,32 |
| Balle | 55298 | 64 | Inactif | 2,51 |
| Pneu | 36864 | 64 | Actif | 2,82 |
| Pneu | 147456 | 64 | Actif | 9,20 |
| Pneu | 147456 | 64 | Inactif | 7,79 |

Le transfert des états réduits coûtait 1 à 12 µs par image dans cette configuration. Le coût d’un corps seul dépend fortement du lancement des passes. Évaluez la qualité de reconstruction et la latence avec le nombre de corps utilisé par votre application.
