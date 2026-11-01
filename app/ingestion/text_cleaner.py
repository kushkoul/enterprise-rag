import re
import unicodedata


def clean_text(text: str) -> str:

    # Normalize Unicode
    text = unicodedata.normalize("NFKC", text)

    # Remove replacement characters
    text = text.replace("\ufffd", "")

    # Convert common bullet characters
    bullet_chars = [
        "\uf0b7",
        "•",
        "▪",
        "●",
        "‣",
        "◦",
    ]

    for char in bullet_chars:
        text = text.replace(char, "-")

    # Normalize whitespace
    text = re.sub(r"[ \t]+", " ", text)

    # Normalize excessive blank lines
    text = re.sub(r"\n\s*\n+", "\n\n", text)

    # Strip individual lines
    text = "\n".join(
        line.strip()
        for line in text.splitlines()
    )

    return text.strip()