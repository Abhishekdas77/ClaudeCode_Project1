"""Export the backend OpenAPI schema to docs/openapi.json (input of the frontend type generator).

    python scripts/export_openapi.py [out.json]

Needs no models, indexes or LLM: only the route definitions are imported.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.api.main import create_app  # noqa: E402


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "openapi.json"
    app = create_app(SimpleNamespace(cors_origins=["http://localhost:5173"], close=lambda: None))  # type: ignore[arg-type]
    out.write_text(json.dumps(app.openapi(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
