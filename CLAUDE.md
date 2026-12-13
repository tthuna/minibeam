# MiniBeam

## Toute PR aboutit à un release

Une PR n'est terminée que lorsqu'elle est fusionnée dans `main` et que le release qui la contient est publié. Suivre les étapes ci-dessous : l'augmentation de `version` (étape 1) se fait dans la PR, la publication (étape 4) après la fusion.

## Nouvelle version : toujours mettre à jour le release et le lanceur

Une nouvelle version n'est terminée que lorsque le release GitHub est publié et que le lanceur la propose.

1. Augmenter `version` dans `Cargo.toml`. Une révision porte une lettre : `0.5.1-b` pour Cargo, publiée et affichée « 0.5.1b ».
2. Si `src/bin/launcher.rs` ou `src/ui.rs` a changé, augmenter aussi `const LAUNCHER` dans `src/bin/launcher.rs`. Sinon, ne pas y toucher.
3. Committer, puis intégrer et pousser le code sur `main` : `gh release create` pose le tag sur `main`.
4. Publier : `uv run python tools/publish.py "Notes de version"` (une seule ligne). Le script lance les tests, compile, crée le release (jeu, lanceur, `versions.txt`).
5. Committer le `versions.txt` mis à jour (« Publie la version X.Y.Z ») et pousser.

Ne pas créer de release ni modifier `versions.txt` à la main.
