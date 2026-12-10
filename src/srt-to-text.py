import argparse
import os
import re


def srt_to_txt(srt_file_path, output_txt_path, format_style):
    """
    Converts an SRT subtitle file into a clean plain text file.
    """
    if not os.path.exists(srt_file_path):
        print(f"Error: The input file '{srt_file_path}' does not exist.")
        return

    with open(srt_file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    clean_lines = []
    prev_line = ""

    for line in lines:
        line = line.strip()

        # Skip empty lines, digits (sequence numbers), and timestamp rows
        if not line or line.isdigit() or "-->" in line:
            continue

        # Clean up HTML/style tags (e.g., <i>text</i>)
        line = re.sub(r"<[^>]*>", "", line)

        # Avoid duplicating consecutive matching lines
        if line != prev_line:
            clean_lines.append(line)
            prev_line = line

    # Format output based on user preference
    join_char = "\n" if format_style == "lines" else " "
    full_text = join_char.join(clean_lines)

    with open(output_txt_path, "w", encoding="utf-8") as f:
        f.write(full_text)

    print(f"Success! Cleaned text saved to: {output_txt_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert SRT subtitle files into clean, plain text transcripts."
    )

    # Required positional argument
    parser.add_argument("input", help="Path to the source .srt file")

    # Optional flags
    parser.add_argument(
        "-o",
        "--output",
        help="Path to the output .txt file (defaults to matching the input filename)",
    )
    parser.add_argument(
        "-f",
        "--format",
        choices=["paragraph", "lines"],
        default="paragraph",
        help="Output layout style: 'paragraph' (space-separated text) or 'lines' (newline-separated fragments). Default is 'paragraph'.",
    )

    args = parser.parse_args()

    # If no output path is given, replace .srt extension with .txt
    output_path = args.output if args.output else os.path.splitext(args.input)[0] + ".txt"

    srt_to_txt(args.input, output_path, args.format)


if __name__ == "__main__":
    main()
