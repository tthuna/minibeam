# MiniBeam

Petit jeu de voitures à carrosserie déformable, en multijoueur, sur six tracés : Nevers Magny-Cours, la route 33 du mont Haruna, Spa-Francorchamps, Montréal tel qu'en 1988, la Nordschleife du Nürburgring et l'Autobahn A 5. Vingt et une voitures, de la Renault Super 5 GT Turbo à la Ferrari F40. Windows 10 ou 11, carte graphique compatible Vulkan ou DirectX 12.

**[Télécharger le lanceur](https://github.com/tthuna/minibeam/releases/latest/download/MiniBeam-Launcher.exe)** : il installe le jeu et le garde à jour.

Si Windows affiche « Windows a protégé votre ordinateur » : Informations complémentaires, puis Exécuter quand même (l'exe n'est pas signé).

Pour jouer à plusieurs, tous les joueurs prennent la même version. L'hôte choisit « Jouer », les autres « Rejoindre un ami » avec son adresse IP (Radmin VPN, port UDP 7777). Chaque PC calcule sa propre voiture : elle répond tout de suite, même avec une connexion lente, et les autres joueurs la voient avec un léger retard.

## Commandes

Par défaut, sur un clavier AZERTY : `Z` `Q` `S` `D` ou les flèches pour conduire, `Espace` pour le frein à main, `R` pour réparer, `F` pour les phares, `C` pour changer de vue (poursuite, capot, devant la grille), `Échap` pour la pause : reprendre, régler les options ou revenir au menu. Seul, la partie s'arrête ; à plusieurs, elle continue.

Le menu **Options** règle les volumes, le plein écran, les touches et la boîte de vitesses. En boîte manuelle, `E` monte et `A` descend, dans l'ordre R, N, 1 à 5 ou 6 selon la boîte du vrai modèle ; la marche arrière s'engage presque à l'arrêt, et le frein ne fait que freiner. En automatique, garder le frein à l'arrêt fait reculer.

Avec **Manuelle + embrayage**, il faut tenir `Maj gauche` pour changer de rapport : rien ne coupe les gaz, et, embrayage enfoncé, le régime monte avec l'accélérateur et redescend dès qu'on le lâche.

Clic maintenu et souris tournent la caméra, la molette l'éloigne, `V` la recentre.

On y choisit aussi :

- **Physique** : réaliste (pneus progressifs, frein moteur, suspensions et différentiel propres à chaque voiture, répartition du couple variable sur les GT-R, volant qui contre-braque de lui-même dans une glissade) ou classique, celle des premières versions, qui part vite en dérapage. Chaque joueur a la sienne.
- **Aide au redressement** (physique réaliste) : à 100 %, le volant contre-braque de lui-même et rattrape les glissades ; plus bas, la voiture glisse davantage et c'est au joueur de contre-braquer. Frein à main tiré, l'aide se coupe, pour lancer un drift. En glisse, un coup de frein en contre-braquant porte le poids sur l'avant et fait basculer la voiture dans un drift de l'autre côté.
- **Gomme des pneus** : Hard (80 % d'adhérence), Medium (100 %), Soft (115 %) ou Hyper-soft (130 %). Les pneus ne s'usent pas.
- **Adhérence** : réglage fin de 50 à 150 %, dans les deux physiques.
- **Rétroviseur** : affiché en haut de l'écran, ou masqué.
- **Compteurs** : arc numérique, cadrans à aiguille, barre de course ou discret. Les voitures à turbo ont une jauge de pression en bar. Les Skyline GT-R ont en plus le cadran du couple envoyé aux roues avant, en kg·m.
- **Antipatinage (TCS)** : coupé, trop de gaz fait patiner les roues, qui perdent leur tenue en virage.
- **Antiblocage (ABS)** : coupé, un frein gardé enfoncé bloque les roues ; il faut freiner par impulsions. Activé, il laisse tourner pendant le freinage.

## Objets à renverser

Cônes, piles de pneus, bottes de paille, barrières en plastique et panneaux de virage bordent tous les tracés, hors de la trajectoire ; sur l'Autobahn, ils forment des chantiers sur la bande d'arrêt d'urgence. Ils volent, roulent et s'entrechoquent, et les plus lourds ralentissent la voiture. Tous les joueurs voient les mêmes. Un objet renversé revient à sa place au bout de 25 secondes, quand personne n'est à proximité.

## Nuit et phares

La ligne **Moment** du menu fait jouer de jour ou de nuit ; là aussi, les joueurs suivent l'hôte. De nuit, les phares s'allument au départ. Les phares escamotables (AE86, RX-7 FC3S et FD3S, NSX, 180SX, F40) sortent du capot à l'allumage et y rentrent à l'extinction. On peut aussi les essayer au garage.

## Circuits

La ligne **Circuit** du menu choisit où se joue la partie hébergée ; les joueurs qui la rejoignent suivent l'hôte. Au mont Haruna, réparer une voiture tombée en contrebas la repose sur la route.

Montréal 1988 est reconstitué à partir du tracé actuel : les virages modifiés depuis sont approximatifs.

La Nordschleife est complète (20,7 km, 290 m de dénivelé). L'Autobahn est un tronçon réel sans limitation de l'A 5, entre Darmstadt et Francfort : 9 km dans chaque sens, reliés par deux boucles de demi-tour qui n'existent pas en vrai.

## Développement

Il faut [Rust](https://rustup.rs). `cargo run` lance le jeu, `cargo run --bin launcher` le lanceur, `cargo test` les tests.

Les scripts de `tools/` fabriquent circuit, textures, voitures (Blender) et sons ; leurs résultats sont déjà dans `assets/`.

## Crédits

Tracé : © contributeurs OpenStreetMap (ODbL). Relief : IGN RGE ALTI (Licence Ouverte) et tuiles altimétriques de la GSI (Geospatial Information Authority of Japan), adaptées ; EU-DEM, produit avec le financement de l'Union européenne (Copernicus), adapté. Textures et ciel : Poly Haven (CC0). Police : Barlow Condensed (OFL). Sons : ElevenLabs.

Projet de fan, sans lien avec les constructeurs automobiles ni le circuit.
