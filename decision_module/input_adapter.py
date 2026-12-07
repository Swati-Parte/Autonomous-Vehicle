import json
from pathlib import Path
from typing import Any


def load_input(path: str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("Input JSON must contain an object.")

    if "lane" not in data or "objects" not in data:
        raise ValueError("Input must contain both 'lane' and 'objects'.")

    if not isinstance(data["lane"], dict):
        raise ValueError("'lane' must be a JSON object.")

    if not isinstance(data["objects"], list):
        raise ValueError("'objects' must be a JSON list.")

    return data
