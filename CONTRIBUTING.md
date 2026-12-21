# Contributing to MiniBeam

Bug reports and small fixes are welcome. Before starting a large change (a new car or track, a physics or network rework), [open an issue](https://github.com/tthuna/minibeam/issues) so we can agree on it first.

## Reporting a bug

Include the game version, your Windows version and graphics card, the car and track, whether you were playing solo or multiplayer, and the steps to reproduce.

## Setup

You need Windows 10 or 11, a Vulkan or DirectX 12 capable graphics card and [Rust](https://rustup.rs).

```sh
cargo run                 # the game
cargo run --bin launcher  # the launcher
cargo test                # the tests
```

The scripts in `tools/` build the tracks, textures, cars (Blender) and sounds. Their output is already in `assets/`.

## Pull requests

- One topic per pull request.
- Run `cargo test` first.
- Code comments and in-game text are in French; keep them that way.
- Do not bump `version` in `Cargo.toml` or edit `versions.txt`: releases are handled by the maintainer.
- Only add assets you have the right to redistribute, and credit them in the README.
- Say what changed, why, and how you tested it.
