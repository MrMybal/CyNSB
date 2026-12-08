---
id: build
title: Compiler et intégrer
description: Configurer les cibles CPU seules ou Vulkan et lier CyNSB à un projet CMake.
section: Manuel
parent: overview
order: 1
sourceRevision: 1
previous: overview
next: baking
---

## Prérequis {#requirements}

Utilisez un compilateur C++20, Ninja et CMake 3.25 ou ultérieur pour les préréglages fournis au format 6. Une configuration CMake directe demande au minimum la version 3.23. Sous Windows, utilisez une console de développement Visual Studio. Placez les sources CyNNL 0.4.0 à côté de CyNSB ou passez `-DCYNNL_DIR=/path/to/CyNNL` à la configuration.

```sh
git clone https://github.com/MrMybal/CyNSB.git
cd CyNSB
```

Fournissez CyNNL 0.4.0 séparément. La branche principale CyNNL actuellement publiée est en version 0.3.0 et ne permet pas de compiler cette version de CyNSB ; son clonage seul ne suffit pas.

## Compilation CPU seule {#cpu}

```sh
cmake --preset cpu-release
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release
```

Ces commandes construisent le cœur, la bibliothèque de préparation, l’outil en ligne de commande et la suite CPU, sans SDK Vulkan, compilateur Slang ni GPU. Le préréglage `cpu-debug` fournit la variante Debug. Les préréglages CPU désactivent les mesures de performance ; ajoutez `-DCYNSB_BUILD_BENCHMARKS=ON` à la configuration pour les compiler.

## Compilation Vulkan {#vulkan}

```sh
cmake --preset vk-release
cmake --build --preset vk-release --parallel
ctest --preset vk-release
```

Le parcours Vulkan nécessite un chargeur Vulkan et un périphérique compatible. CyNNL recherche `slangc` pour compiler les shaders. Le préréglage `vk-debug` construit Debug. Les shaders utilisent SPIR-V 1.6 et l’agencement scalaire. `CYNSB_EMBED_SPIRV=ON` embarque leur code par défaut ; si cette option est désactivée, distribuez les shaders compilés et renseignez `VkNsbSessionDesc::spirvDirectory`.

## Intégration CMake {#integration}

```cmake
set(CYNSB_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
set(CYNSB_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CYNSB_BUILD_BAKE_CLI OFF CACHE BOOL "" FORCE)
set(CYNSB_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
add_subdirectory(external/CyNSB)
target_link_libraries(my_app PRIVATE cynsb::core)
```

Renseignez `CYNNL_DIR` si la dépendance n’est pas dans un dossier voisin. Liez `cynsb::bake` pour la préparation hors ligne ou `cynsb::vk` pour la reconstruction Vulkan. Dans ce dernier cas, activez Vulkan avant d’ajouter CyNSB.

| Cible | Rôle |
| --- | --- |
| `cynsb::core` | FEM, modèles réduits, sessions CPU, fichiers et maillages visuels |
| `cynsb::bake` | Scénarios, PCA, condensation de raideur et apprentissage |
| `cynsb::vk` | Reconstruction visuelle GPU facultative |
| `cynsb-bake` | Préparation de modèles en ligne de commande |
| `cynsb-bench` | Outil facultatif de mesure, de précision et d’export OBJ |

## Paquets installés {#packages}

`CYNSB_USE_INSTALLED_CYNNL=ON` utilise `find_package(CyNNL 0.4 CONFIG REQUIRED)` au lieu d’ajouter les sources. `CYNSB_INSTALL=ON` nécessite ce mode avec dépendance installée. Installez dans le préfixe choisi, puis utilisez `find_package(CyNSB CONFIG REQUIRED)` et les cibles exportées `cynsb::core`, `cynsb::bake` et, si activée, `cynsb::vk`. Les tests demandent aussi doctest, fourni par l’arbre CyNNL voisin, un paquet installé ou `CYNSB_DOCTEST_DIR`.
