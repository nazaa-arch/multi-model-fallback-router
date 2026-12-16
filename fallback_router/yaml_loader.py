"""Zero-dependency YAML subset parser for router configuration files."""

from __future__ import annotations

import os
import re
from typing import Any

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


class YAMLParseError(ValueError):
    """Raised when a YAML configuration document cannot be parsed."""


def _interpolate_env(value: str) -> str:
    """Expand ${VAR} and ${VAR:-default} placeholders from os.environ."""

    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        default = match.group(2)
        env_val = os.environ.get(var_name)
        if env_val is not None and env_val != "":
            return env_val
        return default if default is not None else ""

    return _ENV_PATTERN.sub(_replace, value)


def _strip_comment(line: str) -> str:
    """Strip inline # comments outside single or double quotes."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    """Split text by separator while respecting quotes and nested brackets."""
    parts: list[str] = []
    current: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    depth = 0

    for ch in text:
        if escaped:
            current.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_double:
            current.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            current.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            current.append(ch)
        elif not in_single and not in_double:
            if ch in "[{":
                depth += 1
                current.append(ch)
            elif ch in "]}":
                depth -= 1
                current.append(ch)
            elif ch == sep and depth == 0:
                parts.append("".join(current).strip())
                current = []
                continue
            else:
                current.append(ch)
        else:
            current.append(ch)

    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def _find_mapping_colon(text: str) -> int:
    """Return index of key-value separator ':' outside quotes/brackets, or -1."""
    in_single = False
    in_double = False
    escaped = False
    depth = 0

    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth = max(0, depth - 1)
            elif ch == ":" and depth == 0:
                if idx + 1 == len(text) or text[idx + 1].isspace():
                    return idx
    return -1


def _parse_scalar(raw: str) -> Any:
    """Parse a YAML scalar, inline list, or inline dict."""
    val = raw.strip()
    if val == "" or val in ("null", "Null", "NULL", "~"):
        return None
    if val in ("true", "True", "TRUE"):
        return True
    if val in ("false", "False", "FALSE"):
        return False

    if (val.startswith('"') and val.endswith('"')) or (
        val.startswith("'") and val.endswith("'")
    ):
        inner = val[1:-1]
        if val.startswith('"'):
            inner = (
                inner.replace('\\"', '"')
                .replace("\\n", "\n")
                .replace("\\t", "\t")
                .replace("\\\\", "\\")
            )
        else:
            inner = inner.replace("''", "'")
        return _interpolate_env(inner)

    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item) for item in _split_top_level(inner)]

    if val.startswith("{") and val.endswith("}"):
        inner = val[1:-1].strip()
        if not inner:
            return {}
        result: dict[str, Any] = {}
        for pair in _split_top_level(inner):
            colon_idx = _find_mapping_colon(pair)
            if colon_idx == -1:
                raise YAMLParseError(f"Invalid inline mapping entry: {pair!r}")
            k = str(_parse_scalar(pair[:colon_idx]))
            v = _parse_scalar(pair[colon_idx + 1 :])
            result[k] = v
        return result

    if re.fullmatch(r"[+-]?[0-9]+", val):
        return int(val)
    if re.fullmatch(r"[+-]?([0-9]+\.[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?", val):
        return float(val)

    return _interpolate_env(val)


def _tokenize_lines(text: str) -> list[tuple[int, int, str]]:
    """Return non-empty, non-comment lines as (line_no, indent, content)."""
    tokens: list[tuple[int, int, str]] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        if "\t" in raw_line[: len(raw_line) - len(raw_line.lstrip(" \t"))]:
            raise YAMLParseError(f"Line {line_no}: Tabs are not allowed for indentation")
        cleaned = _strip_comment(raw_line)
        if not cleaned.strip():
            continue
        if cleaned.strip() in ("---", "..."):
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((line_no, indent, cleaned.strip()))
    return tokens


def _parse_block(
    tokens: list[tuple[int, int, str]], index: int, indent: int
) -> tuple[Any, int]:
    """Recursively parse a YAML block starting at tokens[index]."""
    _, first_indent, first_content = tokens[index]
    if first_indent < indent:
        raise YAMLParseError("Unexpected indentation level")

    if first_content.startswith("- ") or first_content == "-":
        return _parse_list(tokens, index, first_indent)
    return _parse_mapping(tokens, index, first_indent)


def _parse_list(
    tokens: list[tuple[int, int, str]], index: int, list_indent: int
) -> tuple[list[Any], int]:
    items: list[Any] = []
    n = len(tokens)

    while index < n:
        line_no, indent, content = tokens[index]
        if indent < list_indent:
            break
        if indent > list_indent:
            raise YAMLParseError(f"Line {line_no}: Unexpected indentation in list")
        if not (content.startswith("- ") or content == "-"):
            break

        rest = "" if content == "-" else content[2:].strip()
        if not rest:
            index += 1
            if index < n and tokens[index][1] > list_indent:
                nested, index = _parse_block(tokens, index, tokens[index][1])
                items.append(nested)
            else:
                items.append(None)
            continue

        colon_idx = _find_mapping_colon(rest)
        if colon_idx != -1:
            # Inline mapping item inside list, e.g. `- name: claude`
            item_dict: dict[str, Any] = {}
            key = str(_parse_scalar(rest[:colon_idx]))
            val_part = rest[colon_idx + 1 :].strip()
            item_indent = list_indent + 2

            if val_part:
                item_dict[key] = _parse_scalar(val_part)
                index += 1
            else:
                index += 1
                if index < n and tokens[index][1] > item_indent:
                    nested, index = _parse_block(tokens, index, tokens[index][1])
                    item_dict[key] = nested
                else:
                    item_dict[key] = None

            if index < n and tokens[index][1] > list_indent:
                sub_indent = tokens[index][1]
                sub_content = tokens[index][2]
                if not (sub_content.startswith("- ") or sub_content == "-"):
                    more_map, index = _parse_mapping(tokens, index, sub_indent)
                    item_dict.update(more_map)
            items.append(item_dict)
        else:
            items.append(_parse_scalar(rest))
            index += 1

    return items, index


def _parse_mapping(
    tokens: list[tuple[int, int, str]], index: int, map_indent: int
) -> tuple[dict[str, Any], int]:
    mapping: dict[str, Any] = {}
    n = len(tokens)

    while index < n:
        line_no, indent, content = tokens[index]
        if indent < map_indent:
            break
        if indent > map_indent:
            raise YAMLParseError(f"Line {line_no}: Unexpected indentation in mapping")
        if content.startswith("- ") or content == "-":
            break

        colon_idx = _find_mapping_colon(content)
        if colon_idx == -1:
            raise YAMLParseError(f"Line {line_no}: Expected key: value mapping, got {content!r}")

        key = str(_parse_scalar(content[:colon_idx]))
        val_part = content[colon_idx + 1 :].strip()
        index += 1

        if val_part:
            mapping[key] = _parse_scalar(val_part)
        else:
            if index < n and (
                tokens[index][1] > map_indent
                or (
                    tokens[index][1] == map_indent
                    and (tokens[index][2].startswith("- ") or tokens[index][2] == "-")
                )
            ):
                nested, index = _parse_block(tokens, index, tokens[index][1])
                mapping[key] = nested
            else:
                mapping[key] = None

    return mapping, index


def parse_yaml(text: str) -> Any:
    """Parse YAML text into Python primitives using the built-in subset parser."""
    tokens = _tokenize_lines(text)
    if not tokens:
        return {}
    result, next_idx = _parse_block(tokens, 0, tokens[0][1])
    if next_idx < len(tokens):
        line_no, _, content = tokens[next_idx]
        raise YAMLParseError(f"Line {line_no}: Trailing content {content!r}")
    return result
