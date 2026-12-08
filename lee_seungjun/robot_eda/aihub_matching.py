"""Pair AI Hub files without modifying their names."""

from dataclasses import dataclass
from pathlib import Path
import unicodedata


def nfc(value: str) -> str:
    return unicodedata.normalize("NFC", value)


@dataclass(frozen=True)
class Pair:
    image: Path
    annotation: Path
    method: str


def match_files(images, annotations) -> list[Pair]:
    """Reserve all direct matches before repairing unmatched JSON stems."""
    image_index = {}
    for path in images:
        key = nfc(path.stem)
        if key in image_index:
            raise ValueError(f"Normalized image collision: {image_index[key]}, {path}")
        image_index[key] = path

    used = set()
    pending = []
    pairs = []

    def assign(key, annotation, method):
        if key in used:
            raise ValueError(f"Multiple annotations for {image_index[key]}: {annotation}")
        used.add(key)
        pairs.append(Pair(image_index[key], annotation, method))

    for annotation in sorted(annotations):
        key = nfc(annotation.stem)
        if key in image_index:
            assign(key, annotation, "nfc")
        else:
            pending.append(annotation)

    unmatched = []
    for annotation in pending:
        try:
            key = nfc(annotation.stem.encode("cp866").decode("utf-8"))
        except UnicodeError:
            unmatched.append(annotation)
            continue
        if key in image_index:
            assign(key, annotation, "cp866_utf8")
        else:
            unmatched.append(annotation)

    missing = image_index.keys() - used
    if unmatched or missing:
        raise ValueError(f"Unmatched JSON={len(unmatched)}, JPG={len(missing)}. "
                         f"Examples: {unmatched[:3]}, {sorted(missing)[:3]}")
    return pairs
