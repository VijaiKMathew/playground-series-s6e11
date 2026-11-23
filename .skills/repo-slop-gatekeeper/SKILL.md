---
name: repo-slop-gatekeeper
description: >
  Comprehensive multi-modal anti-slop gatekeeper for source code, HTML, Markdown prose,
  and Mermaid/SVG diagrams. Audits repositories for AI-generated code smells, empty stubs,
  swallowed exceptions, narrator comments, robotic prose, semantic HTML degradation, broken
  links, and invalid diagram syntax. Emits and maintains automated CI workflows.
license: Apache-2.0
metadata:
  version: "1.0.0"
  tools:
    - flamehaven01/AI-SLOP-Detector
    - yuvrajangadsingh/vibecheck
    - slopscore-lint
    - html-validate
    - lychee
    - "@mermaid-js/mermaid-cli"
---

# Repo Slop Gatekeeper: Multi-Modal AI Slop Detection & CI Gate

This skill provides an automated verification standard to identify, quarantine, and eliminate AI-generated "slop" across codebases prior to pull request merges, team handoffs, or public repository release.

Modern LLMs degrade repository quality across four distinct surfaces:
1. **Source Code**: Empty stubs, swallowed exceptions, dead parameters, hallucinated dependencies, over-engineered boilerplate, and narrator comments.
2. **Technical Prose & Docs**: Formulaic robotic filler ("delve into the rich tapestry", "it is important to remember"), vague overviews, and ungrounded claims.
3. **HTML & Web Assets**: Inline `style="..."` attribute floods, non-existent utility classes, dead `href="#"` links, missing landmarks, and broken `<div>` soup.
4. **Diagrams & Visualizations (Mermaid/SVG)**: Broken syntax, unquoted punctuation in node labels, detached orphan nodes, and spaghetti graphs exceeding GitHub's render limits.

---

## 1. The 4 Pillars of the Anti-Slop Specification

### Pillar I: Code Structure & Implementation Hygiene
Catches superficial AI code generation:
- **Empty Stub Functions & Dead Blocks**: Functions containing only `pass`, `...`, or `return None` with docstrings pretending full implementation.
- **Swallowed Exceptions**: Bare `except:` or `except Exception: pass` without logging, propagation, or recovery.
- **Narrator Comments**: Obvious blow-by-blow narration (`# Here we import libraries`, `# Define the function`, `# Increment i by 1`).
- **Dead Inputs / Hallucinated Signatures**: Unused parameters accepted to satisfy hallucinated abstractions.
- **Tools**:
  - `flamehaven01/AI-SLOP-Detector`: Enforces AST scan -> inspect -> fix -> re-scan loop.
  - `yuvrajangadsingh/vibecheck@v1.13.0`: 40 regex rules targeting deep nesting, `as any` casts, hardcoded credentials, and narrator comments with `--baseline` support.

### Pillar II: Documentation & Robotic Prose Gate
Strips generic LLM output from READMEs, documentation, and docstrings:
- **Forbidden Vocabulary & Clichés**: "delve", "rich tapestry", "testament to", "it's crucial to", "multifaceted", "in conclusion", "comprehensive overview", "fosters innovation".
- **Empty Headings & Redundant Summaries**: Sections repeating introductory paragraphs in slightly varied phrasing without code examples or benchmarks.
- **Tools**:
  - `slopscore-lint` / local prose scanner enforcing maximum density thresholds for generic filler phrases.

### Pillar III: Semantic HTML & Web Asset Validation
Prevents AI-generated HTML degradation in dashboards, docs, and web views:
- **Semantic Structure**: Prohibits plain `<div>` soup where `<header>`, `<main>`, `<nav>`, `<article>`, `<section>`, and `<footer>` belong.
- **Attribute & Class Integrity**: Flags inline `style="..."` spamming and invalid/hallucinated CSS class names.
- **Link & Anchor Hygiene**: Flags dead `href="#"`, empty attributes, or unresolved relative links.
- **Tools**:
  - `html-validate`: Validates WCAG semantics, valid attributes, and document structure.
  - `lychee`: Ultra-fast Rust-based link checker verifying all internal anchors and external URLs.

### Pillar IV: Diagram & Visualization Rigor
Guarantees all embedded diagrams render cleanly on GitHub and in documentation viewers:
- **Syntax & Punctuation Guard**: LLM Mermaid diagrams regularly fail on unquoted characters (parentheses, brackets, colons) in labels (e.g. `A[Step (Phase 1)]` instead of `A["Step (Phase 1)"]`).
- **Complexity Cap**: Flags sprawling diagrams (>35 nodes) that crash SVG renderers or generate unreadable spaghetti.
- **Tools**:
  - `@mermaid-js/mermaid-cli` (`mmdc`): Headless Chromium compilation of every `.mmd` file and Markdown ```mermaid block.

---

## 2. Standard Operating Procedure: Scan -> Inspect -> Fix Loop

When invoked on a branch or prior to publishing a repository:

```mermaid
flowchart TD
    A["Trigger Slop Gate"] --> B["Step 1: Automated Multi-Asset Scan"]
    B --> C{"Any Slop Detected?"}
    C -- "No" --> D["Pass: Green Light for Merge/Release"]
    C -- "Yes" --> E["Step 2: Inspect Quarantine Report"]
    E --> F["Step 3: Surgical Remediation (Delete/Implement)"]
    F --> G["Step 4: Re-scan & Regression Verification"]
    G --> C
```

1. **Step 1: Execute Multi-Asset Scan**:
   Run the unified local audit runner:
   ```bash
   python tools/anti_slop_audit.py --all
   ```
2. **Step 2: Inspect Violations**:
   Categorize findings by severity:
   - `CRITICAL`: Broken diagrams (render crash), dead links, swallowed exceptions, empty stubs in critical paths.
   - `HIGH`: Broken HTML semantics, unquoted mermaid nodes, narrator comments.
   - `MEDIUM`: Robotic prose phrases ("delve", "tapestry"), inline style spam.
3. **Step 3: Surgical Remediation**:
   - Strip all narrator comments.
   - Implement or delete empty stubs (no mock code in production).
   - Quote all node text in Mermaid graphs (`id["text"]`).
   - Replace inline styles with class selectors.
   - Rephrase generic documentation into concrete, factual explanations.
4. **Step 4: Verify Clean State**:
   Rerun audit to ensure exit code 0 before pushing commits or creating PRs.

---

## 3. GitHub Actions CI Configuration (`.github/workflows/anti-slop.yml`)

The production pipeline runs on all Pull Requests and pushes to `main`:

```yaml
name: Anti-Slop Gatekeeper

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  code-slop:
    name: Code & Prose Slop Gate
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'
      - name: Run VibeCheck AI Slop Lint
        uses: yuvrajangadsingh/vibecheck@v1.13.0
        with:
          args: "--severity warning"
      - name: Run Unified Local Slop Scanner
        run: |
          python tools/anti_slop_audit.py --code --prose

  html-and-links:
    name: HTML Semantics & Link Integrity
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Set up Node.js
        uses: actions/setup-node@v4
        with:
          node-version: '20'
      - name: Install html-validate
        run: npm install -g html-validate
      - name: Validate HTML Semantics
        run: npx html-validate "**/*.html" --config .htmlvalidate.json
      - name: Run Lychee Link Checker
        uses: lycheeverse/lychee-action@v2
        with:
          args: "--config .lychee.toml docs/ README.md"
        env:
          GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}

  diagrams:
    name: Mermaid Diagram Validation
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Set up Node.js
        uses: actions/setup-node@v4
        with:
          node-version: '20'
      - name: Install Mermaid CLI
        run: npm install -g @mermaid-js/mermaid-cli
      - name: Compile and Validate Mermaid Blocks
        run: |
          python tools/anti_slop_audit.py --diagrams
```

---

## 4. Pre-Public Release Checklist

Before changing repository visibility from private to public:
- [ ] Zero empty stub functions or unimplemented placeholders.
- [ ] No bare `except: pass` or swallowed error handlers.
- [ ] No AI narrator comments (`# Import libraries`, `# Define main class`).
- [ ] All Mermaid diagrams compile headless through `mmdc` without errors or warnings.
- [ ] No dead `href="#"` or unlinked placeholders in HTML or docs.
- [ ] Prose contains zero instances of formulaic filler ("delve", "testament", "rich tapestry").
- [ ] Local and CI anti-slop workflows pass with exit code 0.
