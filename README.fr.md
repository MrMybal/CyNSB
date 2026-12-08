<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel — ouvrir le HTML téléchargé</a><br>
      <a href="https://github.com/MrMybal/CyNSB">Dépôt</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle"><strong>CyNSB</strong><br>Cy Neural Soft-Body</td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.1.0</strong></a><br><strong>DISTRIBUTION DES SOURCES</strong></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNSB</h1>

Corps déformables en sous-espace neuronal pour les développeurs de moteurs. Préparez un modèle compact à partir d’une simulation par éléments finis Stable Neo-Hookean, avancez les corps sur CPU et reconstruisez des maillages visuels denses avec des passes de calcul Vulkan facultatives.

> **0.1.0 · Distribution des sources**
>
> Nécessite **CyNNL 0.4.0**, fourni séparément. La branche principale CyNNL actuellement publiée est en version 0.3.0 et ne permet pas encore de compiler CyNSB. Consultez les [notes de version et limites connues](VERSION.fr.md).

## Fonctionnement

| Étape | Traitement |
| --- | --- |
| Simulation de référence | FEM Stable Neo-Hookean à tétraèdres linéaires, Euler implicite, Newton–PCG, contacts et frottement |
| Préparation hors ligne | PCA pondérée par la masse, raideur condensée, décodeur résiduel, énergie neuronale facultative et étalonnage de la restitution |
| Exécution CPU | Dynamique modale, repère rigide, protections énergétiques et contacts analytiques plan/sphère/boîte |
| Reconstruction GPU | Base visuelle FP16, évaluation du résidu CyNNL aux sommets de simulation, interpolation et normales |
| Ressource du modèle | Fichier `.cynsb` versionné, contrôlé par CRC32 et écrit atomiquement |

Le code utilise C++20 et Slang, avec CyNNL 0.4.0 pour l’apprentissage et l’inférence. Il n’a pas de dépendance d’exécution à Python, PyTorch, CUDA ou à un moteur particulier. La compilation CPU seule ne demande ni SDK Vulkan ni GPU. Le module Vulkan utilise le contexte du moteur et lui laisse la propriété de l’instance, du périphérique et de la file.

Le [manuel](Documentation/Documentation.html#/fr/overview) décrit la préparation, les sessions CPU, l’intégration Vulkan, l’API publique et les mesures de performance. Téléchargez le dépôt et ouvrez `Documentation/Documentation.html` dans un navigateur ; distribuez son dossier `DocData/` complet à ses côtés. La visionneuse de fichiers GitHub n’exécute pas le lecteur HTML. Le [document technique d’origine en anglais](docs/DESIGN.md) reste disponible.

---

## Installation

Ce dépôt fournit les sources et un manuel hors ligne. Compilez la bibliothèque et les outils avec un compilateur C++20, Ninja et CMake 3.25+ pour les préréglages fournis. Sous Windows, utilisez une console de développement Visual Studio. CyNNL **0.4.0 ou ultérieur** doit être disponible sous forme de sources compatibles ou d’un paquet CMake installé.

## Sources, compilation et bibliothèques nécessaires

```sh
git clone https://github.com/MrMybal/CyNSB.git
cd CyNSB
```

Placez les sources CyNNL 0.4.0 dans `../CyNNL`, ou ajoutez `-DCYNNL_DIR=/path/to/CyNNL` à la configuration. Un paquet installé peut être sélectionné avec `-DCYNSB_USE_INSTALLED_CYNNL=ON`.

```sh
cmake --preset cpu-release
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release
```

Utilisez `vk-release` ou `vk-debug` pour Vulkan ; ils nécessitent aussi un chargeur Vulkan et `slangc`, recherché par CyNNL. `cpu-debug` sélectionne Debug sur CPU. Activez `CYNSB_BUILD_BENCHMARKS=ON` pour compiler l’outil de mesure avec un préréglage CPU.

| Cible CMake | Utilisation |
| --- | --- |
| `cynsb::core` | Modèles, fichiers, FEM, simulation CPU et maillages visuels |
| `cynsb::bake` | Simulation hors ligne, réduction et apprentissage |
| `cynsb::vk` | Reconstruction visuelle Vulkan facultative |
| `cynsb-bake` | Préparation de ressources `.cynsb` en ligne de commande |
| `cynsb-bench` | Mesures CPU/GPU, comparaison de trajectoires et export OBJ facultatifs |

### Préparer et utiliser un modèle

```sh
./build/cpu-release/cynsb-bake --shape ball --latent-dim 16 --backend cpu --quick --out ball.cynsb --eval
```

Sous Windows, utilisez `build/cpu-release/cynsb-bake.exe`. Les formes comprennent `ball`, `beam` et `tire` ; `--backend auto|gpu|cpu` sélectionne le moteur d’apprentissage. `--quick` convient à un premier essai. Le [guide de préparation](Documentation/Documentation.html#/fr/baking) décrit tous les réglages. L’[exemple CPU](Documentation/Documentation.html#/fr/cpu-runtime/example) contrôle les erreurs de chargement, de création, de simulation et de reconstruction. Liez `cynsb::core` et incluez `<cynsb/core/cpu_session.hpp>` pour l’intégrer.

Le [guide d’évaluation](Documentation/Documentation.html#/fr/evaluation) conserve les mesures initiales de CPU, de précision et de GPU RTX 3090, avec leur charge de travail et leurs limites. Relancez `cynsb-bench` pour votre matériel et votre domaine de déformation.

---

## Licence

CyNSB utilise la [licence MIT](LICENSE).

| Bibliothèque · sources | Licence · texte | Utilisation / périmètre |
| --- | --- | --- |
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL) | [MIT](Documentation/DocData/assets/licenses/CyNNL.txt) | Apprentissage/inférence et module Vulkan facultatif ; sources compatibles fournies séparément |
| [doctest](https://github.com/doctest/doctest) | [MIT](Documentation/DocData/assets/licenses/doctest.txt) | Tests uniquement |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Notices MIT / Apache-2.0](https://github.com/KhronosGroup/Vulkan-Headers/tree/main/LICENSES) | En-têtes de compilation Vulkan facultatifs via CyNNL |
| [volk](https://github.com/zeux/volk) | [MIT](Documentation/DocData/assets/licenses/volk.txt) | Chargeur Vulkan facultatif via CyNNL |
| [Slang](https://github.com/shader-slang/slang) | [Licence et notices des composants](https://github.com/shader-slang/slang/blob/master/LICENSE) | Compilateur de shaders, inutilisé en mode CPU seul |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Génération documentaire et lecteur distribué |
| [marked](https://github.com/markedjs/marked), [Prism](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | [Notices MIT](Documentation/DocData/assets/licenses/THIRD-PARTY.txt) | Compilation, coloration syntaxique et assemblage de la documentation |

Conservez les notices complètes distribuées avec les dépendances et leurs composants sous licence distincte. Ce tableau est un index de leurs rôles et conditions.

## Références

- [Manuel français — ouvrir le HTML téléchargé](Documentation/Documentation.html#/fr/overview)
- [Conception technique en anglais](docs/DESIGN.md) · [Notes de version](VERSION.fr.md)
- [Dépôt des sources](https://github.com/MrMybal/CyNSB) · [Suivi des problèmes](https://github.com/MrMybal/CyNSB/issues)

<details>
<summary><strong>AI Usage</strong></summary>

- [Guide principal d’intégration et repères API](DocAI.md)
- [Routes du lecteur et contrats documentaires](Documentation/DocAI.md)

</details>
