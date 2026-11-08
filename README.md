# Truthful or Just Stubborn? Steering a code model to accept valid feedback and reject misleading feedback

Course project (AI Alignment, UT Austin). See `CLAUDE.md` for the full brief and agreed decisions,
`docs/FILE_INDEX.md` for every file, and `docs/DECISIONS.md` for implementation decisions.

## Setup
```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1
uv pip install -r requirements.txt
pytest -q
python scripts/pick_free_gpu.py --verbose
```
