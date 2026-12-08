---
id: licenses
title: Licences
description: Licence CyNSB et rôle des dépendances d’exécution, facultatives et documentaires.
section: Référence
order: 9
sourceRevision: 1
---

## CyNSB {#cynsb}

CyNSB est distribué sous licence MIT. Conservez ses mentions de copyright et d’autorisation lors de la redistribution du logiciel ou de parties substantielles. Le fichier `LICENSE` du dépôt contient les conditions complètes.

## Composants {#components}

| Bibliothèque · sources | Licence · texte | Utilisation / périmètre |
| --- | --- | --- |
| [CyNNL](https://github.com/MrMybal/CyNNL), version 0.4.0 requise | [MIT](assets/licenses/CyNNL.txt) | Apprentissage/inférence CPU et module Vulkan facultatif |
| [doctest](https://github.com/doctest/doctest) | [MIT](assets/licenses/doctest.txt) | Compilation des tests uniquement |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Notices MIT / Apache-2.0](https://github.com/KhronosGroup/Vulkan-Headers/tree/main/LICENSES) | En-têtes de compilation Vulkan facultatifs via CyNNL |
| [volk](https://github.com/zeux/volk) | [MIT](assets/licenses/volk.txt) | Chargeur Vulkan facultatif via CyNNL |
| [Slang](https://github.com/shader-slang/slang) | [Licence et notices des composants](https://github.com/shader-slang/slang/blob/master/LICENSE) | Compilateur de shaders, inutilisé en mode CPU seul |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](assets/licenses/CyDoc.txt) | Génération du manuel et lecteur distribué |
| [marked](https://github.com/markedjs/marked), [Prism](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | [Notices MIT](assets/licenses/THIRD-PARTY.txt) | Compilation, coloration syntaxique et assemblage de la documentation |

Ce tableau est un index. Conservez les notices complètes distribuées avec chaque dépendance et celles des sous-composants sous licence distincte. Les outils documentaires n’ajoutent pas de dépendance C++ à l’exécution. La licence du lecteur ne remplace pas celle de CyNSB.
