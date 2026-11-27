from pathlib import Path
for p in Path('helmet_app/data/evidence').glob('**/*plate*.jpg'):
    print(p)
