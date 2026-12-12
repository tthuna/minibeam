"""Publie la version de Cargo.toml sur GitHub : le lanceur des joueurs la propose aussitôt.
Usage : uv run python tools/publish.py "Notes de version" """
import datetime
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "tthuna/minibeam"  # doit rester d'accord avec SOURCE dans src/bin/launcher.rs


def run(*cmd, **env):
    subprocess.run(cmd, cwd=ROOT, check=True, env=os.environ | env)


def main():
    if len(sys.argv) != 2 or not sys.argv[1].strip() or "\n" in sys.argv[1]:
        sys.exit(__doc__)
    notes = sys.argv[1].strip()
    version = re.search(r'^version = "(\d+\.\d+\.\d+)"', (ROOT / "Cargo.toml").read_text("utf8"), re.M)[1]
    path = ROOT / "versions.txt"
    before = path.read_text("utf8") if path.exists() else ""
    if any(line.startswith(version + " ") for line in before.splitlines()):
        sys.exit(f"{version} déjà publiée : augmente version dans Cargo.toml")
    run("cargo", "test")
    # Les messages de panique contiennent les chemins des sources, donc le nom d'utilisateur Windows.
    # RUSTFLAGS remplace .cargo/config.toml : crt-static est à répéter, sinon il manque VCRUNTIME140.dll chez les joueurs.
    run("cargo", "build", "--release", RUSTFLAGS=f"-C target-feature=+crt-static --remap-path-prefix={Path.home()}=~")
    out = ROOT / "target/publish"
    out.mkdir(parents=True, exist_ok=True)
    game, launcher = out / "MiniBeam.exe", out / "MiniBeam-Launcher.exe"
    shutil.copy(ROOT / "target/release/minibeam.exe", game)
    shutil.copy(ROOT / "target/release/launcher.exe", launcher)
    if any(b"VCRUNTIME140" in exe.read_bytes().upper() for exe in (game, launcher)):
        sys.exit("exe dépendant de vcredist : publication annulée")
    private = [str(Path.home()).encode()] + [w.split("=", 1)[1].strip("\"' ").encode() for w in (ROOT / ".env").read_text("utf8").splitlines() if "=" in w]
    for exe in (game, launcher):
        if any(p and p in exe.read_bytes() for p in private):
            sys.exit(f"{exe.name} contient une clé ou un chemin personnel : publication annulée")
    listing = out / "versions.txt"
    listing.write_text(f"{version} {game.stat().st_size} {datetime.date.today()} {notes}\n{before}", "utf8")
    run("gh", "release", "create", f"v{version}", str(game), str(launcher), str(listing),
        "--repo", REPO, "--title", f"MiniBeam {version}", "--notes", notes)
    shutil.copy(listing, path)  # après coup : un échec de publication ne laisse pas de version fantôme


if __name__ == "__main__":
    main()
