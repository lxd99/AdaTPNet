from pathlib import Path

current_dir = Path(__file__).resolve().parent.parent.parent
path = str(current_dir)
print(type(path))
print(path)
print(current_dir)