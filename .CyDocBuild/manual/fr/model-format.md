---
id: model-format
title: Modèles et format binaire
description: Comprendre les contrôles .cynsb, les sections et l’agencement du modèle réduit.
section: Référence
parent: api
order: 5
sourceRevision: 1
previous: gpu-runtime
next: evaluation
---

## Lire et écrire les modèles {#io}

Incluez `<cynsb/core/format.hpp>`. `loadModel(path)` et `deserializeModel(bytes)` renvoient un `Result<NsbModel>`. `saveModel(model, path)` renvoie un `Status` ; `serializeModel(model)` renvoie un résultat contenant un vecteur d’octets. Vérifiez toujours le résultat avant d’accéder à sa valeur. L’enregistrement utilise un fichier temporaire suivi d’un renommage.

## Format version 1 {#layout}

La bibliothèque porte la version 0.1.0 ; la version du format binaire est définie séparément par `kCynsbFormatVersion = 1`. Les fichiers sont en petit-boutiste. La taille maximale acceptée est de `1 << 31` octets.

| Zone | Agencement |
| --- | --- |
| En-tête | 64 octets ; signature `CYNSB\0\r\n`, version, indicateurs, nombres, taille et CRC32 |
| Table des sections | 32 octets par entrée : identifiant FourCC, indicateurs, décalage, taille, CRC32 et champ réservé |
| Données des sections | Données alignées sur 64 octets, chacune protégée par CRC32 |

| Identifiant | Contenu |
| --- | --- |
| `META` | Forme, mode du corps, dimensions, matériau, amortissement, échelles et statistiques |
| `MESH` | Positions au repos, tétraèdres, surface, ancrages, masses et points de contact |
| `BASE` | Base, raideur modale, échelles des coordonnées et moments gravitationnels |
| `DECN` | Décodeur résiduel facultatif, stocké comme image CyNNL |
| `ENRG` | Réseau d’énergie non linéaire facultatif, stocké comme image CyNNL |

La lecture exige une égalité stricte de version du format et rejette les identifiants inconnus ou dupliqués, les sections mal alignées ou superposées et les sommes de contrôle invalides. Le CRC32 détecte la corruption ; il ne constitue pas une signature d’authenticité.

## Données réduites {#reduced-data}

`NsbModel` possède le maillage tétraédrique, une base agencée par `(vertex * 3 + axis) * latentDim + mode`, la raideur modale `omega2`, la normalisation `qScale`, l’amortissement et les réseaux facultatifs. `validate()` contrôle les dimensions et les valeurs finies. `computeMassProperties()` calcule les masses à partir du maillage et du matériau. Actualisez les données d’énergie au repos après le remplacement d’un réseau par l’interface publique de modification.

Les corps libres emploient un repère rigide au centre de masse ; les corps ancrés utilisent le repère du monde. La reconstruction est `x = c + R * (Xbar + B*q + residual)`. L’exécution accepte jusqu’à 48 coordonnées réduites ; `kMinLatentDim` vaut 4. L’outil en ligne de commande propose 16, 32 et 48 comme choix courants.
