"""Zero-dependency Draft 2020-12 JSON Schema subset validator for Nritya Motion Annotation v1.0.

Validates `data/schema/nritya_motion_annotation_v1.json` (or any `--input` file) against
`data/schema/nritya_motion_annotation.schema.json` checks:
  - $ref resolution into $defs
  - required, additionalProperties
  - type, const, enum, minimum, maximum, exclusiveMinimum, minItems, maxItems
  - recursive object property & array item checks

Usage:
    D:\\dance clone\\.venv\\Scripts\\python.exe "scripts/experimental/phase3_validate_schema.py"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCHEMA = ROOT / "data" / "schema" / "nritya_motion_annotation.schema.json"
DEFAULT_SAMPLE = ROOT / "data" / "schema" / "nritya_motion_annotation_v1.json"

TYPE_MAP: dict[str, tuple[type, ...]] = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "null": (type(None),),
}


def _check_type(val: Any, expected: str) -> bool:
    if expected == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected == "number":
        return (isinstance(val, (int, float)) and not isinstance(val, bool))
    return isinstance(val, TYPE_MAP[expected])


def _resolve_ref(sub: dict[str, Any], root_schema: dict[str, Any]) -> dict[str, Any]:
    if "$ref" not in sub:
        return sub
    ref = sub["$ref"]
    if not ref.startswith("#/"):
        raise ValueError(f"Unsupported external $ref: {ref}")
    cur: Any = root_schema
    for part in ref[2:].split("/"):
        cur = cur[part]
    return cur


def validate_node(val: Any, schema: dict[str, Any], root_schema: dict[str, Any], path: str, errors: list[str]) -> None:
    schema = _resolve_ref(schema, root_schema)

    if "type" in schema:
        allowed = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_check_type(val, t) for t in allowed):
            errors.append(f"{path}: expected type {allowed}, got {type(val).__name__}")
            return

    if "const" in schema and val != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}, got {val!r}")

    if "enum" in schema and val not in schema["enum"]:
        errors.append(f"{path}: {val!r} not in enum {schema['enum']}")

    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if "minimum" in schema and val < schema["minimum"]:
            errors.append(f"{path}: {val} < minimum {schema['minimum']}")
        if "maximum" in schema and val > schema["maximum"]:
            errors.append(f"{path}: {val} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and val <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: {val} <= exclusiveMinimum {schema['exclusiveMinimum']}")

    if isinstance(val, list):
        if "minItems" in schema and len(val) < schema["minItems"]:
            errors.append(f"{path}: len {len(val)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(val) > schema["maxItems"]:
            errors.append(f"{path}: len {len(val)} > maxItems {schema['maxItems']}")
        if "items" in schema:
            for idx, item in enumerate(val):
                validate_node(item, schema["items"], root_schema, f"{path}[{idx}]", errors)

    if isinstance(val, dict):
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in val:
                errors.append(f"{path}: missing required key {req!r}")
        addl = schema.get("additionalProperties", True)
        for k, v in val.items():
            if k in props:
                validate_node(v, props[k], root_schema, f"{path}.{k}", errors)
            elif addl is False:
                errors.append(f"{path}: disallowed additional property {k!r}")
            elif isinstance(addl, dict):
                validate_node(v, addl, root_schema, f"{path}.{k}", errors)


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate Nritya motion annotation JSON against Draft 2020-12 schema.")
    ap.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    ap.add_argument("--input", type=Path, default=DEFAULT_SAMPLE)
    args = ap.parse_args()

    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    doc = json.loads(args.input.read_text(encoding="utf-8"))
    errors: list[str] = []
    validate_node(doc, schema, schema, "$", errors)
    result = {
        "schema": str(args.schema),
        "input": str(args.input),
        "valid": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors[:50],
        "frame_count": len(doc.get("frames", [])),
        "is_synthetic_example": doc.get("is_synthetic_example"),
    }
    print(json.dumps(result, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

