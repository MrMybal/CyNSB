---
id: troubleshooting
title: Dépannage et limites
description: Résoudre les dépendances manquantes, les erreurs de chargement et les trajectoires imprécises ou instables.
section: Manuel
parent: overview
order: 7
sourceRevision: 1
previous: evaluation
next: api
---

## La configuration ne trouve pas CyNNL {#dependency}

Vérifiez `CYNNL_DIR` et le `CMakeLists.txt` de la dépendance. CyNSB demande au minimum CyNNL 0.4.0 ; la branche principale 0.3.0 actuellement publiée ne fournit pas les interfaces nécessaires. Fournissez les sources compatibles ou un paquet CyNNL 0.4 installé. Si les tests sont actifs, vérifiez l’en-tête doctest ou renseignez `CYNSB_DOCTEST_DIR`.

## Vulkan ou Slang est indisponible {#gpu}

Utilisez le préréglage CPU seul pour préparer et simuler sans GPU. Pour Vulkan, vérifiez le chargeur, les capacités du périphérique et la résolution de `slangc` dans CyNNL. Une suite Vulkan ignorée ne constitue pas une exécution GPU. `--backend gpu` demande explicitement l’apprentissage GPU ; `--backend auto` autorise le repli CPU.

## Un modèle ne se charge pas {#files}

Lisez `Result::status().message`. Vérifiez que la ressource est un fichier `.cynsb` complet avec la version exacte du format pris en charge. Récupérez ou régénérez la ressource plutôt que de contourner les contrôles CRC, de taille ou d’agencement. Consultez le [format binaire](doc:model-format#layout).

## La déformation est stable mais imprécise {#accuracy}

Comparez une trajectoire à la FEM avec `--eval` ou `bake::compareRollout`. Examinez les charges échantillonnées, la dimension réduite, l’erreur du décodeur et les rapports de volume. Un apprentissage plus long ne crée pas les modes de déformation absents de la base et des trajectoires. La forte torsion d’une poutre est un cas difficile documenté. De petites différences de restitution d’une balle décalent les impacts suivants : choisissez une durée de comparaison adaptée à l’usage.

L’API actuelle de contact utilise des colliders externes analytiques ; les contacts entre corps et avec des maillages triangulaires arbitraires sortent de ce périmètre. Un maillage visuel plus dense améliore le rendu, pas la dimension de l’état physique.

## Les protections d’exécution s’activent {#guards}

Examinez `guardActivations` et `recoveries`, les forces appliquées, le pas temporel et l’amplitude des coordonnées. Utilisez un pas applicatif fixe et recherchez les mouvements hors du domaine d’apprentissage. La protection énergétique et la limitation des coordonnées visent à borner les états ; elles ne certifient pas leur précision. Réexaminez la préparation et la référence si ces protections s’activent fréquemment.

## Signaler un problème reproductible {#issues}

Utilisez le [suivi des problèmes CyNSB](https://github.com/MrMybal/CyNSB/issues). Indiquez les versions, options de compilation, forme, graine, commande concernée et un petit exemple sans données privées. Précisez le mode CPU seul ou Vulkan et le moteur CPU ou GPU employé pour l’apprentissage.
