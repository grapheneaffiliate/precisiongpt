"""Build a standalone results reader from this folder. No network access."""
from pathlib import Path
import json,re
d=Path(__file__).resolve().parent
digests=dict(re.findall(r'\{"(\w+)","([a-f0-9]{64})"\}',(d/'panel.hpp').read_text()))
assert set(digests)=={'field','signed'}
script=(d/'analysis.js').read_text().replace('__DIGESTS__',json.dumps(digests))
assert '</script' not in script
page=(d/'screen.html').read_text().replace('__ANALYSIS__',script)
(d/'Results.html').write_text(page)
