import json
from pathlib import Path
from typing import Any, Dict


def log_json(record: Dict[str, Any], path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def print_table(rows, columns) -> None:
    widths = [len(c) for c in columns]
    for row in rows:
        for i, col in enumerate(columns):
            widths[i] = max(widths[i], len(str(row.get(col, ""))))
    fmt = "  ".join("{:<" + str(w) + "}" for w in widths)
    print(fmt.format(*columns))
    print(fmt.format(*["-" * w for w in widths]))
    for row in rows:
        print(fmt.format(*[row.get(col, "") for col in columns]))

