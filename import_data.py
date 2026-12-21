from pathlib import Path
from zipfile import ZipFile

root = Path(__file__).resolve().parent
downloads = Path.home() / "Downloads"
for archive, directory, names in [
    ("public_data.zip", "data/raw", ["train.csv"]),
    ("starting_kit.zip", "starter_kit", [
        "README.md", "frozen_model.py", "make_submission.py", "requirements.txt"
    ]),
]:
    with ZipFile(downloads / archive) as source:
        for name in names:
            target = root / directory / name
            data = source.read(name)
            if target.exists():
                if target.read_bytes() != data:
                    raise SystemExit(f"Existing file differs: {target}")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as output:
                    output.write(data)
            print(f"Verified {target}")
