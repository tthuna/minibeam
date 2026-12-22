# MiniBeam

A small multiplayer car game with deformable bodywork, on six tracks: Nevers Magny-Cours, Route 33 on Mount Haruna, Spa-Francorchamps, Montreal as it was in 1988, the Nürburgring Nordschleife and the A 5 Autobahn. Twenty-one cars, from the Renault Super 5 GT Turbo to the Ferrari F40. Windows 10 or 11 with a Vulkan or DirectX 12 compatible graphics card.

**[Download the launcher](https://github.com/tthuna/minibeam/releases/latest/download/MiniBeam-Launcher.exe)**: it installs the game and keeps it up to date.

If Windows shows "Windows protected your PC": More info, then Run anyway (the exe is not signed).

To play together, everyone needs the same version. The host picks "Jouer" (Play), the others "Rejoindre un ami" (Join a friend) with the host's IP address (Radmin VPN, UDP port 7777). Each PC simulates its own car: it responds instantly, even on a slow connection, and other players see it with a slight delay.

The game's menus are in French.

## Controls

By default, on an AZERTY keyboard: `Z` `Q` `S` `D` or the arrow keys to drive, `Space` for the handbrake, `R` to repair, `F` for the headlights, `C` to change view (chase, hood, front grille), `Esc` to pause: resume, change options or return to the menu. Solo, the game stops; in multiplayer, it keeps running.

The **Options** menu sets volume, full screen, key bindings and gearbox. In manual mode, `E` shifts up and `A` shifts down, through R, N, 1 to 5 or 6 depending on the gearbox of the real model; reverse engages when almost stopped, and the brake only brakes. In automatic mode, holding the brake while stopped makes the car reverse.

With **Manuelle + embrayage** (manual + clutch), hold `Left Shift` to change gear: nothing cuts the throttle, and with the clutch pressed, the revs climb with the accelerator and drop as soon as you let go.

Hold a mouse button and move to orbit the camera, scroll to zoom out, press `V` to recenter it.

The same menu also offers:

- **Physics**: realistic (progressive tires, engine braking, suspension and differential specific to each car, variable torque split on the GT-Rs, a steering wheel that countersteers on its own in a slide) or classic, the physics of the first versions, which drifts easily. Each player has their own.
- **Recovery assist** (realistic physics): at 100%, the wheel countersteers on its own and catches slides; lower, the car slides more and countersteering is up to you. With the handbrake pulled, the assist turns off so you can start a drift. While sliding, a dab of brake with countersteer moves weight to the front and flicks the car into a drift the other way.
- **Tire compound**: Hard (80% grip), Medium (100%), Soft (115%) or Hyper-soft (130%). Tires do not wear.
- **Grip**: fine adjustment from 50 to 150%, in both physics modes.
- **Rear-view mirror**: shown at the top of the screen, or hidden.
- **Images par seconde** (graphics page): *Économe* stays at 60 fps or just above (72 on a 144 Hz screen); *Écran* matches the screen, smoother but harder on the graphics card.
- **Gauges**: digital arc, needle dials, race bar or minimal. Turbo cars have a boost gauge in bar. Skyline GT-Rs also have the gauge for torque sent to the front wheels, in kg·m.
- **Traction control (TCS)**: when off, too much throttle spins the wheels, which lose grip in corners.
- **Anti-lock brakes (ABS)**: when off, holding the brake locks the wheels, so you have to pump it. When on, it keeps them turning while braking.

## Knockable objects

Cones, tire stacks, straw bales, plastic barriers and corner signs line every track, off the racing line; on the Autobahn, they form roadworks on the hard shoulder. They fly, roll and collide, and the heavier ones slow the car down. All players see the same ones. A knocked-over object returns to its place after 25 seconds, once nobody is nearby.

## Night and headlights

The **Moment** (time of day) line in the menu sets day or night; players follow the host here too. At night, headlights are on from the start. Pop-up headlights (AE86, RX-7 FC3S and FD3S, NSX, 180SX, F40) rise from the hood when switched on and retract when switched off. You can also try them in the garage.

## Tracks

The **Circuit** line in the menu picks where the hosted game takes place; players who join follow the host. On Mount Haruna, repairing a car that fell off puts it back on the road.

Montreal 1988 is reconstructed from the current layout: corners changed since then are approximate.

The Nordschleife is complete (20.7 km, 290 m of elevation change). The Autobahn is a real derestricted stretch of the A 5, between Darmstadt and Frankfurt: 9 km in each direction, joined by two turnaround loops that do not exist in real life.

## Development

You need [Rust](https://rustup.rs). `cargo run` starts the game, `cargo run --bin launcher` the launcher, `cargo test` the tests. See [CONTRIBUTING.md](CONTRIBUTING.md).

The scripts in `tools/` build the tracks, textures, cars (Blender) and sounds; their output is already in `assets/`.

## Credits

Track data: © OpenStreetMap contributors (ODbL). Elevation: IGN RGE ALTI (Licence Ouverte) and GSI (Geospatial Information Authority of Japan) elevation tiles, adapted; EU-DEM, produced with funding by the European Union (Copernicus), adapted. Textures and sky: Poly Haven (CC0). Font: Barlow Condensed (OFL). Sounds: ElevenLabs.

Fan project, not affiliated with the car makers or the circuit.
