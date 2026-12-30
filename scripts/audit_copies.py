"""Emit candidate data movement sites. A hit does not imply a runtime copy."""
import csv
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
SUFFIXES = {".rs", ".py", ".kt", ".c", ".cpp", ".h", ".java", ".cu", ".wgsl", ".js", ".ts", ".tsx"}
SKIP = {"node_modules", "target", "build", "dist", "test", "tests", "androidTest", "benches", ".gradle"}
PATTERNS = {
    "GPU": r"\b(?:memcpy_\w+|copy_buffer_to_buffer|write_buffer|upload|read_lease|read_into|readback|copy_buffer_to_texture|create_buffer_init|clone_htod|clone_dtoh|cudaMemcpy\w*)\s*\(",
    "RAM": r"\b(?:copy_from_slice|clone_from_slice|extend_from_slice|copy_nonoverlapping|memcpy|memmove|arraycopy|copyTo|copyOf|copyOfRange|copy_within|to_vec|to_bytes|toByteArray|to_owned|to_list|tobytes|deepcopy|copyfile|copyfileobj|copy)\s*\(",
    "I/O": r"\b(?:write_all|write|read_exact|read_bytes|write_bytes|readBytes|writeBytes|read_to_end|send_to|send_contribution|send_owned|write_chunk|send_encoded|receive_into|readinto)\s*\(",
    "ownership": r"\b(?:clone|cloned|collect|into_bytes|from_owner|from_slice|from_iter|into_host|materialize|split_off)\s*(?:::<[^;]*?>)?\(",
}
RULES = [(name, re.compile(pattern)) for name, pattern in PATTERNS.items()]


def sources():
    for folder in ("apps", "crates", "backends", "theta_model", "scripts", "infrastructure"):
        for path in sorted((ROOT / folder).rglob("*")):
            if (path.suffix in SUFFIXES and not SKIP.intersection(path.relative_to(ROOT).parts)
                    and path.is_file() and not path.is_symlink() and path != Path(__file__).resolve()):
                yield path
    yield ROOT / "theta"
    yield ROOT / "theta_ops.py"


def sites(path):
    lines = path.read_text(encoding="utf8").splitlines()
    skip = False
    for line_no, line in enumerate(lines, 1):
        code = line.strip()
        if skip:
            if line == "}":
                skip = False
            continue
        if (path.suffix == ".rs" and line == "#[cfg(test)]" and line_no < len(lines)
                and lines[line_no].startswith("mod tests {")):
            skip = True
            continue
        if code.startswith(("//", "#", "/*")):
            continue
        for name, pattern in RULES:
            for match in pattern.finditer(line):
                if re.search(r"(?:fn|def|fun|function)\s+$", line[:match.start()]):
                    continue
                method = match.group().split("(")[0].split("::")[0].strip()
                yield path.relative_to(ROOT), line_no, match.start()+1, name, method


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("file", "line", "column", "category", "operation"))
    for source in sources():
        writer.writerows(sites(source))
