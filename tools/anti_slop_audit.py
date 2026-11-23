#!/usr/bin/env python3
"""
Anti-Slop Audit Tool & Repository Gatekeeper
Portable multi-asset scanner for AI-generated code smells, empty stubs, swallowed
exceptions, narrator comments, formulaic robotic prose, HTML slop, and broken Mermaid diagrams.

Conforms to AGENTS.md portability standards (dynamic root resolution relative to __file__).
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Ignored directories
IGNORED_DIRS = {
    ".git",
    ".venv",
    ".worktrees",
    ".skills",
    "harness2",
    "__pycache__",
    ".ruff_cache",
    ".pytest_cache",
    "node_modules",
    "catboost_info",
    "artifacts",
    "scratch",
    "data",
}

# AI Prose Clichés & Robotic Phrases
ROBOTIC_PROSE_PATTERNS = [
    r"\bdelve(?:s|d|ing)?\b",
    r"\brich\s+tapestry\b",
    r"\btestament\s+to\b",
    r"\bit(?:'s|\s+is)\s+important\s+to\s+(?:note|remember|consider)\b",
    r"\bmultifaceted\b",
    r"\bconsequently\s+and\s+furthermore\b",
    r"\bseamlessly\s+integrat(?:e|es|ed|ing)\b",
    r"\bgame-changer\b",
    r"\bfoster(?:s|ed|ing)?\s+innovation\b",
    r"\bin\s+this\s+comprehensive\s+(?:guide|overview|analysis)\b",
]

# AI Narrator Comment Patterns in Code
NARRATOR_COMMENT_PATTERNS = [
    r"^\s*#\s*(?:Now|Here|Next),?\s+we\s+(?:import|define|initialize|call|calculate|return|load|train|run)\b",
    r"^\s*#\s*Define\s+(?:the\s+)?(?:function|class|method|variable|constant|pipeline)\b",
    r"^\s*#\s*Import\s+(?:the\s+)?(?:required|necessary|all)\s+(?:libraries|modules|packages)\b",
    r"^\s*#\s*Return\s+(?:the\s+)?(?:result|output|response|final|prediction)\b",
    r"^\s*#\s*Check\s+if\s+.*\s+is\s+valid\b",
    r"^\s*#\s*Increment\s+\w+\s+by\s+1\b",
]


@dataclass
class Finding:
    category: str  # CODE, PROSE, HTML, DIAGRAM
    severity: str  # CRITICAL, HIGH, MEDIUM, LOW
    file_path: str
    line: int
    message: str
    snippet: str | None = None


class AntiSlopAuditor:
    def __init__(self, root: Path, extra_ignored: set[str] | None = None):
        self.root = root
        self.ignored = IGNORED_DIRS.union(extra_ignored or set())
        self.findings: list[Finding] = []

    def should_ignore(self, path: Path) -> bool:
        for part in path.parts:
            if part in self.ignored:
                return True
        return False

    def scan_python_code(self, file_path: Path):
        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            self.findings.append(
                Finding("CODE", "MEDIUM", str(file_path.relative_to(self.root)), 1, f"Failed to read file: {e}")
            )
            return

        lines = content.splitlines()

        # Check narrator comments
        for idx, line in enumerate(lines, start=1):
            for pat in NARRATOR_COMMENT_PATTERNS:
                if re.search(pat, line, re.IGNORECASE):
                    self.findings.append(
                        Finding(
                            "CODE",
                            "HIGH",
                            str(file_path.relative_to(self.root)),
                            idx,
                            f"AI Narrator Comment detected: '{line.strip()}'",
                            snippet=line.strip(),
                        )
                    )

        # Parse AST for empty stubs and swallowed exceptions
        try:
            tree = ast.parse(content, filename=str(file_path))
        except SyntaxError:
            return  # Caught by syntax linter

        for node in ast.walk(tree):
            # Check for swallowed exceptions: except ...: pass
            if (
                isinstance(node, ast.ExceptHandler)
                and len(node.body) == 1
                and isinstance(node.body[0], ast.Pass)
            ):
                name = "bare except" if node.type is None else ast.unparse(node.type)
                self.findings.append(
                    Finding(
                        "CODE",
                        "CRITICAL",
                        str(file_path.relative_to(self.root)),
                        node.lineno,
                        f"Swallowed exception detected: 'except {name}: pass'",
                        snippet=lines[node.lineno - 1].strip() if node.lineno <= len(lines) else None,
                    )
                )

            # Check for empty stub functions (docstring + pass or just pass or ...)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = node.body
                # Filter out docstring
                real_body = [
                    stmt for stmt in body
                    if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str))
                ]
                # If only 'pass' or '...' or return None
                if len(real_body) == 1:
                    stmt = real_body[0]
                    is_stub = (
                        isinstance(stmt, ast.Pass)
                        or (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and stmt.value.value is Ellipsis)
                        or (isinstance(stmt, ast.Return) and stmt.value is None)
                    )

                    # Don't flag abstract methods or overload or protocol
                    decorators = [ast.unparse(d) for d in node.decorator_list]
                    is_abstract = any(
                        "abstractmethod" in d or "overload" in d for d in decorators
                    )
                    if is_stub and not is_abstract:
                        self.findings.append(
                            Finding(
                                "CODE",
                                "HIGH",
                                str(file_path.relative_to(self.root)),
                                node.lineno,
                                f"Empty stub function detected: '{node.name}()'",
                                snippet=lines[node.lineno - 1].strip() if node.lineno <= len(lines) else None,
                            )
                        )

    def scan_prose_file(self, file_path: Path):
        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return

        lines = content.splitlines()
        for idx, line in enumerate(lines, start=1):
            # Skip code fences inside markdown
            if line.strip().startswith("```"):
                continue
            # Strip inline code spans before checking prose clichés
            clean_line = re.sub(r"`[^`]*`", "", line)
            for pat in ROBOTIC_PROSE_PATTERNS:
                m = re.search(pat, clean_line, re.IGNORECASE)
                if m:
                    self.findings.append(
                        Finding(
                            "PROSE",
                            "MEDIUM",
                            str(file_path.relative_to(self.root)),
                            idx,
                            f"Robotic AI prose cliché detected: '{m.group(0)}'",
                            snippet=line.strip()[:100],
                        )
                    )

    def scan_html_file(self, file_path: Path):
        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return

        lines = content.splitlines()
        inline_style_count = 0
        for idx, line in enumerate(lines, start=1):
            # Check for dead href="#"
            if re.search(r'href\s*=\s*["\']#["\']', line):
                self.findings.append(
                    Finding(
                        "HTML",
                        "HIGH",
                        str(file_path.relative_to(self.root)),
                        idx,
                        "Dead anchor stub detected: href='#'",
                        snippet=line.strip()[:100],
                    )
                )

            # Count inline style attributes
            if 'style="' in line or "style='" in line:
                inline_style_count += line.count("style=")

            # Check for placeholder lorem ipsum
            if re.search(r'\blorem\s+ipsum\b', line, re.IGNORECASE):
                self.findings.append(
                    Finding(
                        "HTML",
                        "CRITICAL",
                        str(file_path.relative_to(self.root)),
                        idx,
                        "Unfinished placeholder text: 'Lorem ipsum'",
                        snippet=line.strip()[:100],
                    )
                )

        if inline_style_count > 25:
            self.findings.append(
                Finding(
                    "HTML",
                    "MEDIUM",
                    str(file_path.relative_to(self.root)),
                    1,
                    f"Excessive inline styles ({inline_style_count} occurrences). Refactor into CSS classes.",
                )
            )

    def scan_mermaid_diagrams(self, file_path: Path):
        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return

        lines = content.splitlines()
        in_mermaid = False
        mermaid_block: list[str] = []
        block_start = 0

        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()
            if stripped.startswith("```mermaid"):
                in_mermaid = True
                block_start = idx
                mermaid_block = []
                continue
            elif in_mermaid and stripped == "```":
                in_mermaid = False
                self._validate_mermaid_content(
                    "\n".join(mermaid_block),
                    file_path,
                    block_start,
                )
                mermaid_block = []
                continue

            if in_mermaid:
                mermaid_block.append(line)

    def _validate_mermaid_content(self, text: str, file_path: Path, start_line: int):
        rel_path = str(file_path.relative_to(self.root))
        lines = text.splitlines()

        # Determine diagram type: flowchart, graph, sequenceDiagram, classDiagram, etc.
        first_meaningful_line = ""
        for line in lines:
            trimmed = line.strip()
            if trimmed and not trimmed.startswith("%%"):
                first_meaningful_line = trimmed
                break

        is_flowchart = first_meaningful_line.startswith(("flowchart", "graph"))

        if is_flowchart:
            for offset, line in enumerate(lines):
                # Detect unquoted special characters in node definitions like id[Text (Parens)]
                # Valid syntax requires quotes: id["Text (Parens)"]
                unquoted_brackets = re.findall(r'(\w+)\[([^"\'\n]+[()/:][^"\'\n]*)\]', line)
                for node_id, inner in unquoted_brackets:
                    if "(" in inner or ")" in inner:
                        self.findings.append(
                            Finding(
                                "DIAGRAM",
                                "HIGH",
                                rel_path,
                                start_line + offset + 1,
                                f"Unquoted special character in Mermaid node '{node_id}': Use quotes: {node_id}[\"{inner}\"]",
                                snippet=line.strip(),
                            )
                        )

        # If mmdc (Mermaid CLI) is available, run full compile check
        mmdc_bin = shutil.which("mmdc")
        if mmdc_bin:
            with tempfile.NamedTemporaryFile(suffix=".mmd", mode="w", delete=False) as tf:
                tf.write(text)
                tf_name = tf.name
            out_svg = tf_name + ".svg"
            try:
                proc = subprocess.run(
                    [mmdc_bin, "-i", tf_name, "-o", out_svg],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if proc.returncode != 0:
                    err_msg = proc.stderr.strip().splitlines()[-1] if proc.stderr else "Compilation failed"
                    self.findings.append(
                        Finding(
                            "DIAGRAM",
                            "CRITICAL",
                            rel_path,
                            start_line,
                            f"Mermaid compilation failed under mmdc: {err_msg}",
                        )
                    )
            except (OSError, subprocess.SubprocessError) as err:
                logger.debug("Failed running mmdc compile check: %s", err)
            finally:
                Path(tf_name).unlink(missing_ok=True)
                Path(out_svg).unlink(missing_ok=True)

    def run(self, scan_code=True, scan_prose=True, scan_html=True, scan_diagrams=True):
        for path in self.root.rglob("*"):
            if not path.is_file() or self.should_ignore(path):
                continue

            # Python Code
            if scan_code and path.suffix == ".py":
                self.scan_python_code(path)

            # Markdown prose & diagrams
            if path.suffix in {".md", ".mdx"}:
                if scan_prose:
                    self.scan_prose_file(path)
                if scan_diagrams:
                    self.scan_mermaid_diagrams(path)

            # HTML files
            if scan_html and path.suffix in {".html", ".htm"}:
                self.scan_html_file(path)
                if scan_diagrams:
                    self.scan_mermaid_diagrams(path)

            # Standalone .mmd files
            if scan_diagrams and path.suffix == ".mmd":
                self._validate_mermaid_content(
                    path.read_text(encoding="utf-8", errors="replace"),
                    path,
                    1,
                )


def main():
    parser = argparse.ArgumentParser(description="Multi-Asset Anti-Slop Audit Tool")
    parser.add_argument("--code", action="store_true", help="Scan source code only")
    parser.add_argument("--prose", action="store_true", help="Scan documentation prose only")
    parser.add_argument("--html", action="store_true", help="Scan HTML web assets only")
    parser.add_argument("--diagrams", action="store_true", help="Scan Mermaid/SVG diagrams only")
    parser.add_argument("--all", action="store_true", help="Scan all assets (default)")
    parser.add_argument("--json", action="store_true", help="Output findings as JSON")
    parser.add_argument("--max-critical", type=int, default=0, help="Max allowed critical issues")
    parser.add_argument("--max-high", type=int, default=0, help="Max allowed high issues")

    args = parser.parse_args()

    # If none specified, run all
    if not (args.code or args.prose or args.html or args.diagrams):
        scan_all = True
    else:
        scan_all = args.all

    scan_code = scan_all or args.code
    scan_prose = scan_all or args.prose
    scan_html = scan_all or args.html
    scan_diagrams = scan_all or args.diagrams

    auditor = AntiSlopAuditor(REPO_ROOT)
    auditor.run(
        scan_code=scan_code,
        scan_prose=scan_prose,
        scan_html=scan_html,
        scan_diagrams=scan_diagrams,
    )

    if args.json:
        print(json.dumps([asdict(f) for f in auditor.findings], indent=2))
        sys.exit(0)

    # Console Summary
    counts = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
    for f in auditor.findings:
        counts[f.severity] = counts.get(f.severity, 0) + 1

    print("\n" + "=" * 65)
    print(" 🛡️  ANTI-SLOP REPOSITORY AUDIT REPORT")
    print("=" * 65)
    print(f" Root Directory: {REPO_ROOT}")
    print(f" Findings Total: {len(auditor.findings)} "
          f"(Critical: {counts['CRITICAL']}, High: {counts['HIGH']}, "
          f"Medium: {counts['MEDIUM']}, Low: {counts['LOW']})")
    print("=" * 65 + "\n")

    if not auditor.findings:
        print("✅ Clean repository! Zero slop violations detected.\n")
        sys.exit(0)

    for f in auditor.findings:
        color = {
            "CRITICAL": "\033[91m",  # Red
            "HIGH": "\033[93m",      # Yellow
            "MEDIUM": "\033[94m",    # Blue
            "LOW": "\033[90m",       # Gray
        }.get(f.severity, "")
        reset = "\033[0m"
        print(f"[{color}{f.severity}{reset}] [{f.category}] {f.file_path}:{f.line}")
        print(f"  └─ {f.message}")
        if f.snippet:
            print(f"     Snippet: {f.snippet}")

    print("\n" + "-" * 65)
    critical_fail = counts["CRITICAL"] > args.max_critical
    high_fail = counts["HIGH"] > args.max_high

    if critical_fail or high_fail:
        print(f"❌ AUDIT FAILED: Exceeded violation threshold (Critical: {counts['CRITICAL']}/{args.max_critical}, High: {counts['HIGH']}/{args.max_high})")
        sys.exit(1)
    else:
        print("⚠️ AUDIT PASSED WITH WARNINGS (Within allowed thresholds)")
        sys.exit(0)


if __name__ == "__main__":
    main()
