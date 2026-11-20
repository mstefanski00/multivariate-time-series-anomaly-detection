"""Presentation helpers; ML computation lives in src.inference."""


def _extract_server_id(stem: str) -> str:
    parts = stem.split("_")
    for i, part in enumerate(parts):
        if part == "id" and i + 1 < len(parts):
            return parts[i + 1]
    return "?"


def machine_display_name(stem: str) -> str:
    return f"Serwer SMD-{_extract_server_id(stem)}"


def model_display_name(stem: str) -> str:
    return f"Model LSTM-AE-V9-SMD-{_extract_server_id(stem)}"
