# Translate video

Traduit une vidéo (arabe, italien, allemand, chinois, japonais… 40 langues) en **français, italien, arabe ou anglais**, entièrement sur GitHub Actions, gratuit, sans service externe payant.

## Utilisation
1. **Releases → Draft a new release** : crée un tag (ex. `v1`), dépose ta vidéo (mp4, mov, mkv, webm), publie.
2. **Actions → Traduire une vidéo → Run workflow** : choisis la langue de sortie (`fr`, `it`, `ar`, `en` ou plusieurs : `fr,en`). La langue parlée dans la vidéo est détectée automatiquement.
3. 15–30 min plus tard, la vidéo traduite `…__FR.mp4` et ses sous-titres `.srt` apparaissent dans la même release.

## Les champs du formulaire
| Champ | Ce qu'il faut mettre |
|---|---|
| 0) Nombre de vidéos | Combien de vidéos de la release traduire en même temps : `1`, `3`… ou `toutes`. Chaque vidéo tourne sur sa propre machine, en parallèle ; si une échoue, les autres continuent |
| 1) Langue de SORTIE | La langue dans laquelle tu veux la vidéo : `fr`, `it`, `ar`, `en` (ou `fr,en`) |
| 2) Voix off | **auto** (conseillé) : voix d'homme pour un homme, de femme pour une femme. Détection par un modèle de reconnaissance de voix (98,7 % de réussite), y compris pour les voix graves de femme ou les voix âgées ; repli sur la hauteur de voix si le modèle est indisponible. Interview homme + femme : la voix suit chaque phrase. Ou imposer homme / femme. (Arabe : voix d'homme uniquement) · **originale** : AUCUNE voix off — la vidéo garde sa voix et son son d'origine tels quels, et reçoit de gros sous-titres très lisibles dans la langue du champ 1 (traduits, ou simple transcription si c'est la langue parlée) |
| 3) Sous-titres | **bandeau karaoké en haut** : bandeau noir en haut avec filet tricolore, mot prononcé surligné en or, la vidéo est légèrement réduite dessous (rien n'est caché, côtés en flou) · **aucun** : pas de texte incrusté (le .srt est quand même fourni) |
| 4) Tag | Vide = dernière release |
| 5) Nom de la vidéo | Laisser **vide**. Sert seulement à traduire UNE vidéo précise (le champ 0 est alors ignoré) |
| 6) Langue PARLÉE | Laisser `auto` (détection automatique). À forcer (`ar`, `de`, `zh`…) seulement si la détection se trompe |
| 7) Voix d'origine | 0.05 = à peine audible, 0 = coupée. La musique de fond est **toujours** supprimée |
| 8) Qualité | `medium` conseillé |

## Ce que fait le workflow
- **Transcription** : faster-whisper (local, horodatage au mot près).
- **Traduction** : NLLB-200 de Meta (local, hors ligne).
- **Voix off** : Piper (local). Chaque phrase démarre quand la personne commence à parler et son débit est ajusté pour finir avec elle.
- **Musique supprimée** : la voix est isolée par Demucs ; seule la voix d'origine (sans musique) est gardée, et uniquement pendant que la personne parle. Le son d'origine de la vidéo n'est jamais réutilisé tel quel. Si la séparation échoue, la voix d'origine est coupée (aucune musique ne peut passer).
- **Voix « originale »** : pas de traduction de la voix ; sous-titres fixes (pas de karaoké), blancs, gras, plus gros, contour noir épais, 2 lignes courtes maximum, affichés assez longtemps pour être lus (au moins 1,3 s, ~15 caractères par seconde).
- **Sous-titres karaoké** dans un bandeau en haut ; la vidéo de sortie garde exactement le format de l'entrée (horizontale ou verticale).

Lancement manuel uniquement, aucune exécution automatique.

## Fiabilité et suivi
- **Champs vérifiés avant de démarrer** : une erreur de saisie s'affiche en clair en 10 secondes, sans lancer de traduction.
- **Une machine par vidéo** : si une vidéo échoue, les autres continuent.
- **Réessais automatiques** sur chaque téléchargement, installation et envoi. Les modèles sont mis en cache.
- **Une phrase dont la voix échoue est sautée** (son sous-titre reste) au lieu de faire planter la vidéo.
- **Contrôle final** : la durée et le son de la vidéo produite sont vérifiés avant publication.
- **Traçable** : chaque job affiche un tableau (langue détectée, phrases, accélérations, retards, durée de chaque étape, avertissements). Un **Bilan** récapitule toutes les vidéos à la fin du run. Le rapport détaillé `rapport_….json` et une copie de la vidéo sont dans les artefacts du run pendant 7 jours.
- **Vidéos longues (plus de 20 min, jusqu'à 3 h)** : découpées automatiquement en parties d'environ 10 min, coupées sur des pauses (jamais au milieu d'une phrase). La langue et la voix sont décidées une seule fois pour toute la vidéo, les parties sont traduites en parallèle (une machine chacune), puis recollées en une seule vidéo, un seul .srt et une seule transcription. Une vidéo de 2 h prend environ le temps d'une vidéo de 20 min. Si une partie échoue (après un nouvel essai automatique), la vidéo n'est pas publiée et le bilan dit quelle partie pose problème.
- **Refus clairs** : vidéo sans son, muette, corrompue, sans parole ou de plus de 3 h → message d'erreur qui dit quoi faire.
- **Fichier transcription** : ses deux premières lignes indiquent la langue retenue (et les langues comparées en cas de doute) et la voix choisie.
- Les anciens résultats d'une vidéo retraitée sont remplacés ; les fichiers devenus obsolètes sont supprimés de la release.

Crédit : reconnaissance homme/femme — [voice-gender-classifier](https://github.com/JaesungHuh/voice-gender-classifier) (MIT).
