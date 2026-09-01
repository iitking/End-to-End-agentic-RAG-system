import re
import unicodedata


class TextCleaner:
    """Preprocesses raw extracted document text to remove artifacts while preserving structure."""

    # Regex patterns for common repetitive headers, footers, and page counters
    PAGE_NUMBER_PATTERN = re.compile(r"(?i)(?:page\s+\d+\s+of\s+\d+|\bpage\s+\d+\b)", re.MULTILINE)
    REPEATED_WHITESPACE = re.compile(r"[ \t]+")
    EXCESSIVE_NEWLINES = re.compile(r"\n{3,}")

    @classmethod
    def clean(cls, text: str) -> str:
        if not text:
            return ""

        # 1. Normalize Unicode (e.g., smart quotes, ligatures, accents)
        cleaned = unicodedata.normalize("NFKC", text)

        # 2. Strip null bytes and non-printable control chars except \n and \t
        cleaned = "".join(ch for ch in cleaned if ch == "\n" or ch == "\t" or unicodedata.category(ch)[0] != "C")

        # 3. Remove standalone page number indicators
        cleaned = cls.PAGE_NUMBER_PATTERN.sub("", cleaned)

        # 4. Collapse inline repeated horizontal spaces
        lines = [cls.REPEATED_WHITESPACE.sub(" ", line).strip() for line in cleaned.split("\n")]

        # 5. Rejoin and collapse excessive consecutive blank lines
        cleaned = "\n".join(lines)
        cleaned = cls.EXCESSIVE_NEWLINES.sub("\n\n", cleaned)

        return cleaned.strip()
