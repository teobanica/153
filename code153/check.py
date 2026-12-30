"""Run the standard checks of Sections 2-9. See README.md for the separate calculations."""
import subprocess
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("Enable assertions by removing -O or PYTHONOPTIMIZE.")
root = Path(__file__).resolve().parent
for name in ['powers', 'examples', 'generic', 'moments','order9','prime5','binary_check','witness','burnside']:
    result = subprocess.run([sys.executable, "-B", name+".py"], cwd=root,
                            check=True, text=True, stdout=subprocess.PIPE)
    reference = (root / (name+".txt")).read_text(encoding="ascii")
    if result.stdout != reference:
        raise RuntimeError("Reference mismatch for "+name)
    print(name+": passed")
