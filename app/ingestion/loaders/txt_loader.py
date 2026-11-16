from pathlib import Path

from app.ingestion.loaders.base import BaseDocumentLoader, DocumentUnit, compute_sha256

MAX_TXT_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

# Non-standard control characters (ASCII < 32 excluding \t(9), \n(10), \r(13), plus DEL(127))
STANDARD_WHITESPACE_BYTES = {9, 10, 13}


def count_non_text_control_bytes(raw_bytes: bytes) -> tuple[int, int]:
    """
    Count NUL bytes and non-standard control bytes in raw binary data.
    Returns: (nul_count, control_char_count)
    """
    nul_count = 0
    control_count = 0

    for b in raw_bytes:
        if b == 0:
            nul_count += 1
            control_count += 1
        elif (b < 32 and b not in STANDARD_WHITESPACE_BYTES) or b == 127:
            control_count += 1

    return nul_count, control_count


class TextLoader(BaseDocumentLoader):
    """
    Validated plain-text document loader with UTF-8/CP1252 cascade,
    control-character binary defense, and line-number tracking.
    """

    @property
    def supported_extensions(self) -> tuple[str, ...]:
        return (".txt",)

    def load(self, file_path: str | Path) -> list[DocumentUnit]:
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"Text file not found: {file_path}")

        if path.suffix.lower() != ".txt":
            raise ValueError(f"The provided file is not a text file: {path.name}")

        file_size = path.stat().st_size
        if file_size == 0:
            raise ValueError("Uploaded text file is empty.")

        if file_size > MAX_TXT_FILE_SIZE:
            raise ValueError(
                f"Text file size ({file_size} bytes) exceeds limit of {MAX_TXT_FILE_SIZE} bytes."
            )

        with path.open("rb") as f:
            raw_bytes = f.read()

        if not raw_bytes:
            raise ValueError("Uploaded text file is empty.")

        # --------------------------------------------------
        # 1. Binary & Control-Character Safeguards
        # --------------------------------------------------
        nul_count, control_count = count_non_text_control_bytes(raw_bytes)

        # Rule 1: Absolute zero tolerance for NUL bytes
        if nul_count > 0:
            raise ValueError("Binary content detected: file contains null bytes and is not valid text.")

        # Rule 2: Control character threshold: > 5 occurrences OR ratio > 0.005 (0.5%)
        ratio = control_count / len(raw_bytes) if len(raw_bytes) > 0 else 0
        if control_count > 0 and (control_count > 5 or ratio > 0.005):
            raise ValueError(
                f"Binary or malformed content detected: file contains {control_count} control characters "
                f"({ratio:.2%} density)."
            )

        # --------------------------------------------------
        # 2. Encoding Cascade: utf-8-sig -> utf-8 -> cp1252
        # --------------------------------------------------
        decoded_text: str | None = None
        for encoding in ("utf-8-sig", "utf-8", "cp1252"):
            try:
                decoded_text = raw_bytes.decode(encoding)
                break
            except UnicodeDecodeError:
                continue

        if decoded_text is None:
            raise ValueError(
                "Unsupported text encoding: failed to decode file using UTF-8 or Windows-1252."
            )

        if not decoded_text.strip():
            raise ValueError("File contains only whitespace or no readable text.")

        document_hash = compute_sha256(path)

        # --------------------------------------------------
        # 3. Line Number Tracking and Block Extraction
        # --------------------------------------------------
        raw_lines = decoded_text.splitlines(keepends=False)
        units: list[DocumentUnit] = []
        current_block_lines: list[str] = []
        block_start_line = 0
        unit_index = 0

        for line_idx, line in enumerate(raw_lines, start=1):
            stripped_line = line.strip()

            if stripped_line:
                if not current_block_lines:
                    block_start_line = line_idx
                current_block_lines.append(line)
            else:
                # Blank line marks end of paragraph block
                if current_block_lines:
                    block_end_line = line_idx - 1
                    block_text = "\n".join(current_block_lines).strip()
                    if block_text:
                        unit_index += 1
                        location = (
                            f"Lines {block_start_line}-{block_end_line}"
                            if block_start_line != block_end_line
                            else f"Line {block_start_line}"
                        )
                        units.append(
                            {
                                "source": path.name,
                                "text": block_text,
                                "location": location,
                                "doc_type": "txt",
                                "unit_index": unit_index,
                                "document_hash": document_hash,
                                "line_start": block_start_line,
                                "line_end": block_end_line,
                            }
                        )
                    current_block_lines = []

        # Flush trailing block if file does not end with blank line
        if current_block_lines:
            block_end_line = len(raw_lines)
            block_text = "\n".join(current_block_lines).strip()
            if block_text:
                unit_index += 1
                location = (
                    f"Lines {block_start_line}-{block_end_line}"
                    if block_start_line != block_end_line
                    else f"Line {block_start_line}"
                )
                units.append(
                    {
                        "source": path.name,
                        "text": block_text,
                        "location": location,
                        "doc_type": "txt",
                        "unit_index": unit_index,
                        "document_hash": document_hash,
                        "line_start": block_start_line,
                        "line_end": block_end_line,
                    }
                )

        if not units:
            raise ValueError("File contains only whitespace or no readable text.")

        return units
