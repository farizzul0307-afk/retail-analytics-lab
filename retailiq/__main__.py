from .pipeline import run
from .pipeline import build_page
r, s = run()
build_page()
print(f"results written to docs/results.json in {s:.0f}s")
