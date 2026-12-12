"""Génère les sons avec ElevenLabs puis les convertit en .ogg (boucles sans raccord audible).
Clé : ELEVENLABS_API_KEY dans l'environnement ou dans .env à la racine du projet.
Usage : uv run python tools/build_sounds.py [nom ...]   (ne refait pas un mp3 déjà présent)"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
OUT, RAW = ROOT / "assets/sounds", ROOT / "assets/sounds/raw"
DRY = "Realistic dry field recording, no music, no voice. "
# nom : (description, durée en s, boucle)
SOUNDS = {
    "idle": ("Subaru Impreza WRX flat-four boxer engine idling steadily at 900 rpm, deep burbling exhaust, close exhaust microphone, constant rpm", 8, True),
    "mid": ("Subaru Impreza WRX flat-four boxer engine held at constant 3500 rpm under load, throaty rumbling exhaust, onboard, perfectly steady pitch", 8, True),
    "high": ("Steady loud drone of a four-cylinder rally car engine on a dyno held at exactly 6000 rpm, constant note, no gear change, no rev variation, close exhaust", 8, True),
    "skid": ("Car tires screeching continuously on dry asphalt during a long drift, steady squeal", 6, True),
    "wind": ("Steady wind rush and tire road noise heard from a car at high speed, constant, no engine", 8, True),
    "gravel": ("Car tires rolling fast through a loose gravel trap, stones spraying under the chassis, continuous", 6, True),
    "ambience": ("Birds singing in a French countryside meadow on a sunny day, clear birdsong, light breeze in trees", 15, True),
    "crash": ("Violent car crash into a steel guard rail, crumpling metal and breaking glass, single impact", 3, False),
    "bump": ("Short dull car body thud, light metal fender impact, single hit", 1, False),
    "blowoff": ("Subaru turbo blow-off valve release, short pshhh flutter", 1, False),
    "shift": ("Race car sequential gearbox shift clunk, short mechanical click", 0.5, False),
    "click": ("Soft modern menu interface click, short", 0.5, False),
    "ratchet": ("Short pneumatic impact wrench burst in a car garage, tightening one wheel nut", 1.2, False),
}


def key():
    if os.environ.get("ELEVENLABS_API_KEY"):
        return os.environ["ELEVENLABS_API_KEY"]
    env = ROOT / ".env"
    for l in env.read_text("utf8").splitlines() if env.exists() else []:
        if l.startswith("ELEVENLABS_API_KEY="):
            return l.split("=", 1)[1].strip().strip("\"'")
    return ""


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or SOUNDS:
        prompt, seconds, loop = SOUNDS[name]
        mp3 = RAW / f"{name}.mp3"
        if not mp3.exists():
            if not key():
                sys.exit("Clé absente : renseigne ELEVENLABS_API_KEY dans .env")
            # La clé passe par stdin : jamais visible dans la liste des processus.
            config = f'header = "xi-api-key: {key()}"\nheader = "Content-Type: application/json"\n'
            body = RAW / "request.json"
            body.write_text(json.dumps({"text": DRY + prompt, "duration_seconds": seconds, "prompt_influence": 0.6,
                                        "model_id": "eleven_text_to_sound_v2", "loop": loop}))
            tmp = RAW / "response.tmp"
            r = subprocess.run(["curl", "-sS", "-K", "-", "-w", "%{http_code}", "--data-binary", f"@{body}", "-o", str(tmp),
                                "https://api.elevenlabs.io/v1/sound-generation"], input=config.encode(), capture_output=True)
            body.unlink()
            if r.stdout.decode() != "200":
                sys.exit(f"ElevenLabs {r.stdout.decode()} : {tmp.read_text('utf8', 'replace')[:400]} {r.stderr.decode()}")
            tmp.replace(mp3)
        # Boucle : la fin est fondue dans le début sur 0,5 s.
        f = ("[0]aformat=sample_rates=44100:channel_layouts=mono,"
             "dynaudnorm=f=250:g=7,loudnorm=I=-16:TP=-1.5,aresample=44100,silenceremove=start_periods=1:start_threshold=-45dB,asplit=2[a][b];"
             "[a]atrim=start=0.5,asetpts=PTS-STARTPTS[t];[b]atrim=end=0.5,asetpts=PTS-STARTPTS[h];"
             "[t][h]acrossfade=d=0.5:c1=qsin:c2=qsin") if loop else \
            "[0]aformat=sample_rates=44100:channel_layouts=mono,silenceremove=start_periods=1:start_threshold=-45dB,alimiter=limit=0.9"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp3), "-filter_complex", f, "-c:a", "libvorbis", "-q:a", "5",
                        str(OUT / f"{name}.ogg")], check=True)
        print(name, "ok")


if __name__ == "__main__":
    main()
