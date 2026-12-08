# CyNSB 0.1.0

## Disponibilité

Distribution des sources. La version est déclarée par le projet CMake racine. Aucun statut de maturité Alpha, Beta ou Stable n’est établi pour cette version, et ce dépôt ne fournit pas de paquet CyNSB précompilé.

CyNNL 0.4.0 ou une version ultérieure compatible doit être fourni séparément, sous forme de sources ou de paquet. La branche principale CyNNL actuellement publiée est en version 0.3.0 ; son clonage ne suffit pas. Les tâches de compilation GitHub nécessitent la publication de la dépendance compatible avant de pouvoir réussir.

## Capacités incluses

- FEM tétraédrique Stable Neo-Hookean de référence, intégration implicite et contacts analytiques.
- Réduction PCA hors ligne, raideur condensée, apprentissage du décodeur résiduel, énergie neuronale facultative et étalonnage de la restitution.
- Sessions de corps réduits sur CPU avec forces, impulsions, reconstruction et limites spatiales.
- Reconstruction visuelle dense Vulkan/Slang facultative, base FP16 et évaluation intégrée du décodeur CyNNL.
- Format de modèle `.cynsb` version 1 avec validation CRC32 et enregistrement atomique.
- Outil de préparation, suites CPU/Vulkan, mesures de performance et export OBJ.
- Manuel hors ligne anglais et français utilisant CyDoc **0.2.0**, avec les deux éditions correspondantes du README.

## Limites connues

- Les modèles réduits approchent le domaine de déformation représenté par leur base et leurs trajectoires d’apprentissage. Une forte torsion de poutre peut produire des erreurs décimétriques.
- Le moment des rebonds dépend fortement de la restitution ; les comparaisons longues de balle peuvent diverger après plusieurs impacts.
- L’interface de contact expose des plans, sphères et boîtes analytiques ; elle ne traite pas les collisions avec des maillages triangulaires arbitraires ni entre corps déformables.
- Augmenter le nombre de sommets visuels n’accroît pas la dimension du modèle physique. La reconstruction GPU demande un périphérique Vulkan et des outils compatibles.
- Le réseau d’énergie facultatif peut être rejeté par les critères d’acceptation au profit de la dynamique quadratique condensée.

Ce fichier ne maintient pas de liste distincte de bugs confirmés. Consultez le [suivi des problèmes](https://github.com/MrMybal/CyNSB/issues) pour les signalements et le [manuel](Documentation/Documentation.html#/fr/troubleshooting) pour le diagnostic.
