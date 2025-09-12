import re
import sys
from pathlib import Path

def snake_to_camel(name: str) -> str:
    """Convert snake_case to camelCase."""
    parts = name.split("_")
    return parts[0] + "".join(word.capitalize() for word in parts[1:])

def replace_snake_with_camel(text: str) -> str:
    """Replace all snake_case occurrences in text with camelCase."""
    # Match valid identifiers with underscores
    pattern = re.compile(r"\b[a-z]+(?:_[a-z0-9]+)+\b")
    return pattern.sub(lambda m: snake_to_camel(m.group()), text)

def convert_file(input_path: Path, output_path: Path = None):
    """Convert all snake_case to camelCase in a file."""
    text = input_path.read_text(encoding="utf-8")
    converted = replace_snake_with_camel(text)
    if output_path is None:
        output_path = input_path
    output_path.write_text(converted, encoding="utf-8")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python snake_to_camel.py <file> [<output_file>]")
        sys.exit(1)

    input_file = Path(sys.argv[1])
    output_file = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    convert_file(input_file, output_file)
    print(f"Converted {input_file} → {output_file or input_file}")
