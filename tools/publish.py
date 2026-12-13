"""Publie la version de Cargo.toml sur GitHub : le lanceur des joueurs la propose aussitôt.
Usage : uv run python tools/publish.py "Notes de version" """
import datetime
import hashlib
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
    # Cargo impose un tiret avant la lettre de révision : « 0.5.1-b » est publiée « 0.5.1b ».
    version = "".join(re.search(r'^version = "(\d+\.\d+\.\d+)(?:-([a-z]))?"', (ROOT / "Cargo.toml").read_text("utf8"), re.M).groups(""))
    path = ROOT / "versions.txt"
    before = path.read_text("utf8") if path.exists() else ""
    if any(line.startswith(version + " ") for line in before.splitlines()):
        sys.exit(f"{version} déjà publiée : augmente version dans Cargo.toml")
    # Même lanceur tant que son code ne change pas : sa réputation auprès de Windows s'accumule.
    sources = "".join((ROOT / f).read_text("utf8") for f in ("src/bin/launcher.rs", "src/ui.rs"))
    number = re.search(r"const LAUNCHER: u32 = (\d+);", sources)[1]
    digest = hashlib.sha256(sources.encode()).hexdigest()[:16]
    kept = next((line.split() for line in before.splitlines() if line.startswith("launcher ")), None)
    if kept and (kept[1] == number) != (kept[3] == digest):
        sys.exit("Code du lanceur et LAUNCHER (src/bin/launcher.rs) doivent changer ensemble")
    games = "".join(line + "\n" for line in before.splitlines() if not line.startswith("launcher "))
    run("cargo", "test")
    # Les messages de panique contiennent les chemins des sources, donc le nom d'utilisateur Windows.
    # RUSTFLAGS remplace .cargo/config.toml : crt-static est à répéter, sinon il manque VCRUNTIME140.dll chez les joueurs.
    run("cargo", "build", "--release", RUSTFLAGS=f"-C target-feature=+crt-static --remap-path-prefix={Path.home()}=~")
    out = ROOT / "target/publish"
    out.mkdir(parents=True, exist_ok=True)
    game, launcher = out / "MiniBeam.exe", out / "MiniBeam-Launcher.exe"
    shutil.copy(ROOT / "target/release/minibeam.exe", game)
    if kept and kept[1] == number:
        run("gh", "release", "download", "--repo", REPO, "--pattern", launcher.name, "--dir", str(out), "--clobber")
        if launcher.stat().st_size != int(kept[2]):
            sys.exit("Le lanceur en ligne ne correspond pas à versions.txt : publication annulée")
    else:
        shutil.copy(ROOT / "target/release/launcher.exe", launcher)
    if any(b"VCRUNTIME140" in exe.read_bytes().upper() for exe in (game, launcher)):
        sys.exit("exe dépendant de vcredist : publication annulée")
    private = [str(Path.home()).encode()] + [w.split("=", 1)[1].strip("\"' ").encode() for w in (ROOT / ".env").read_text("utf8").splitlines() if "=" in w]
    for exe in (game, launcher):
        if any(p and p in exe.read_bytes() for p in private):
            sys.exit(f"{exe.name} contient une clé ou un chemin personnel : publication annulée")
    listing = out / "versions.txt"
    listing.write_text(f"launcher {number} {launcher.stat().st_size} {digest}\n"
                       f"{version} {game.stat().st_size} {datetime.date.today()} {notes}\n{games}", "utf8")
    run("gh", "release", "create", f"v{version}", str(game), str(launcher), str(listing),
        "--repo", REPO, "--title", f"MiniBeam {version}", "--notes", notes, "--latest")
    shutil.copy(listing, path)  # après coup : un échec de publication ne laisse pas de version fantôme


if __name__ == "__main__":
    main()
