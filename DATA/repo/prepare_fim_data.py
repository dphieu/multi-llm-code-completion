from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from tqdm import tqdm

SPECIAL_TOKENS = {
    "repo_name":  "<|repo_name|>",
    "file_sep":   "<|file_sep|>",
    "fim_prefix": "<|fim_prefix|>",
    "fim_suffix": "<|fim_suffix|>",
    "fim_middle": "<|fim_middle|>",
    "endoftext":  "<|endoftext|>",
}
T = SPECIAL_TOKENS

INCLUDE_EXTS   = {".py"}          # Python-only
SKIP_DIRS      = {
    ".git", "__pycache__", ".venv", "venv", "env",
    "dist", "build", ".tox", ".mypy_cache", ".pytest_cache", ".eggs",
}
MAX_FILE_BYTES = 512 * 1024        # 512 KB hard limit per file
MIN_LINES_SECT = 2                 # (4) mỗi phần FIM ≥ 2 dòng
MIN_LINES_FILE = MIN_LINES_SECT * 3   # cần ≥ 6 dòng để có split hợp lệ
PROXY_ENV_KEYS = (
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy",
    "GIT_HTTP_PROXY", "GIT_HTTPS_PROXY",
)

# Node types được coi là "top-level definition" trong tree-sitter-python
_DEF_NODE_TYPES = frozenset({
    "function_definition",
    "async_function_definition",
    "class_definition",
    "decorated_definition",
})

# Tree-sitter initialisation  (optional; graceful fallback to AST/regex)
def _init_treesitter():
    """
    Khởi tạo tree-sitter Parser cho Python.
    Hỗ trợ cả tree-sitter ≥ 0.22 (API mới) và < 0.22 (API cũ).
    Trả về Parser hoặc None nếu không cài.
    """
    try:
        import tree_sitter_python as tspython
        from tree_sitter import Language, Parser

        try:                                   # API mới (≥ 0.22)
            lang   = Language(tspython.language())
            parser = Parser(lang)
        except TypeError:                      # API cũ (< 0.22)
            lang   = Language(tspython.language, "python")
            parser = Parser()
            parser.set_language(lang)

        return parser
    except Exception as exc:
        print(f"[warn] tree-sitter-python unavailable ({exc}); "
              "falling back to stdlib-ast + regex.")
        return None


_TS_PARSER: Optional[object] = _init_treesitter()

def _ts_parse(source: str):
    """
    Parse source bằng tree-sitter.
    Trả về (tree, lines) hoặc (None, lines) nếu parser không khả dụng.
    """
    lines = source.splitlines(keepends=True)
    if _TS_PARSER is None:
        return None, lines
    try:
        tree = _TS_PARSER.parse(source.encode("utf-8"))
        return tree, lines
    except Exception:
        return None, lines


# Tokenizer wrapper  (HF → tiktoken → whitespace fallback)
class Tokenizer:
    def __init__(self, model_name: Optional[str] = None, prefer_tiktoken: bool = False):
        self._enc = None
        self._count_cache: Dict[int, int] = {}
        self._cache_limit = 20000

        if model_name and not prefer_tiktoken:
            try:
                from transformers import AutoTokenizer
                self._enc = AutoTokenizer.from_pretrained(
                    model_name, use_fast=True, trust_remote_code=True
                )
                print(f"[tokenizer] Loaded HF tokenizer: {model_name}")
                return
            except Exception as e:
                print(f"[warn] HF tokenizer failed ({e}); trying tiktoken…")
        try:
            import tiktoken
            self._enc = tiktoken.get_encoding("cl100k_base")
            print("[tokenizer] Using tiktoken cl100k_base")
        except Exception:
            print("[warn] tiktoken unavailable; falling back to whitespace split")

    def count(self, text: str) -> int:
        # Cache nhẹ để tránh tokenize lặp lại cùng chuỗi rất dài.
        key = hash(text)
        cached = self._count_cache.get(key)
        if cached is not None:
            return cached

        if self._enc is None:
            result = len(text.split())
        else:
            try:
                if hasattr(self._enc, "decode"):          # HF tokenizer
                    result = len(self._enc.encode(text, add_special_tokens=False))
                else:
                    result = len(self._enc.encode(text))   # tiktoken
            except Exception:
                result = len(text.split())

        if len(self._count_cache) >= self._cache_limit:
            self._count_cache.clear()
        self._count_cache[key] = result
        return result

# Repo cloning
def _clone_failed_due_to_proxy(stderr: str) -> bool:
    stderr = stderr.lower()
    return (
        "127.0.0.1 port 9" in stderr
        or "couldn't connect to server" in stderr
        or "failed to connect" in stderr
        or "proxy" in stderr
    )


def _clone_one(url: str, dest: Path, timeout: int = 120) -> bool:
    if dest.exists():
        return True
    try:
        r = subprocess.run(
            ["git", "clone", "--depth", "1", "--quiet", url, str(dest)],
            capture_output=True, text=True, timeout=timeout,
        )
        if r.returncode == 0:
            return True

        stderr = (r.stderr or r.stdout or "").strip()
        if _clone_failed_due_to_proxy(stderr):
            git_env = os.environ.copy()
            for key in PROXY_ENV_KEYS:
                git_env.pop(key, None)
            if dest.exists():
                shutil.rmtree(dest, ignore_errors=True)
            retry = subprocess.run(
                [
                    "git",
                    "-c", "http.proxy=",
                    "-c", "https.proxy=",
                    "clone",
                    "--depth",
                    "1",
                    "--quiet",
                    url,
                    str(dest),
                ],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=git_env,
            )
            if retry.returncode == 0:
                return True
            stderr = (retry.stderr or retry.stdout or "").strip()

        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        if stderr:
            print(f"[clone error] {url}: {stderr}")
        return False
    except Exception as e:
        print(f"[clone error] {url}: {e}")
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        return False

def clone_repos(
    repo_list: List[Dict],
    repos_dir: Path,
    max_workers: int = 4,
) -> List[Tuple[str, Path]]:
    repos_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (repo["name"], repo["url"],
         repos_dir / re.sub(r"[^a-zA-Z0-9_.-]", "_", repo["name"]))
        for repo in repo_list
    ]
    results: List[Tuple[str, Path]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_clone_one, url, dest): (name, dest)
                for name, url, dest in tasks}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Cloning repos"):
            name, dest = futs[fut]
            if fut.result():
                results.append((name, dest))
            else:
                print(f"[skip] Failed to clone {name}")
    return results


# File collection  (Python-only)
def collect_files(repo_path: Path) -> List[Path]:
    files: List[Path] = []
    for root, dirs, fnames in os.walk(repo_path):
        dirs[:] = [d for d in dirs
                   if d not in SKIP_DIRS and not d.endswith(".egg-info")]
        for fname in fnames:
            fp = Path(root) / fname
            if fp.suffix.lower() not in INCLUDE_EXTS:
                continue
            try:
                if fp.stat().st_size > MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            files.append(fp)
    return sorted(files)


def read_file(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None

# Python source pre-processing
def remove_toplevel_comments(source: str) -> str:
    """
    Xóa tất cả các dòng `# comment` là **con trực tiếp** của module node
    (tức là không nằm trong bất kỳ hàm hay class nào).

    Sử dụng tree-sitter để xác định chính xác.  Fallback về heuristic
    indent = 0 nếu tree-sitter không khả dụng.

    Ghi chú: string literal (docstring) ở module level KHÔNG bị xóa vì
    chúng có giá trị ngữ nghĩa.
    """
    tree, lines = _ts_parse(source)

    if tree is not None:
        root = tree.root_node
        rows_to_drop: Set[int] = set()

        for child in root.children:
            # Chỉ xóa node type "comment" là con trực tiếp của module
            if child.type == "comment":
                for row in range(child.start_point[0], child.end_point[0] + 1):
                    rows_to_drop.add(row)

        if not rows_to_drop:
            return source

        cleaned = "".join(
            line for i, line in enumerate(lines) if i not in rows_to_drop
        )
        return re.sub(r"\n{3,}", "\n\n", cleaned)

    # Fallback: heuristic 
    # Chỉ xóa dòng bắt đầu với # ở indent=0 và không nằm bên trong def/class
    inside_block = False
    result: List[str] = []
    for line in lines:
        stripped = line.lstrip()
        indent   = len(line) - len(stripped)
        if indent == 0 and stripped.startswith(("def ", "class ", "async def ")):
            inside_block = True
        if indent == 0 and stripped.startswith("#"):
            continue                    # top-level comment → bỏ
        result.append(line)
    return "".join(result)


# Chunking long files by class / function  (tiêu chí 7)
def chunk_file_by_definitions(
    source: str,
    tokenizer: Tokenizer,
    max_tokens: int,
) -> List[str]:
    """
    Nếu `source` vừa trong `max_tokens` → trả về [source].

    Nếu quá dài → chia theo ranh giới định nghĩa top-level:
      chunk_i = (module header) + (definition_i)

    Module header = tất cả câu lệnh cấp module KHÔNG phải def/class
    (import, assignment, __all__, ...).

    Mỗi chunk vẫn là Python hợp lệ (có đủ import để hiểu context).
    """
    if tokenizer.count(source) <= max_tokens:
        return [source]

    tree, lines = _ts_parse(source)
    if tree is None:
        return [source]                # không thể parse → giữ nguyên

    root = tree.root_node
    header_rows: Set[int] = set()
    def_ranges:  List[Tuple[int, int]] = []   # (start_line, end_line) 0-indexed

    for child in root.children:
        if child.type in _DEF_NODE_TYPES:
            def_ranges.append((child.start_point[0], child.end_point[0]))
        elif child.type != "comment":
            # Đưa vào header: import, assignment, module docstring, ...
            for row in range(child.start_point[0], child.end_point[0] + 1):
                header_rows.add(row)

    if not def_ranges:
        return [source]                # không có def/class → không chia được

    header = "".join(lines[r] for r in sorted(header_rows) if r < len(lines))
    header_str = header.rstrip("\n")

    chunks: List[str] = []
    for start, end in def_ranges:
        def_text = "".join(lines[start:end + 1])
        chunk = f"{header_str}\n\n{def_text}" if header_str else def_text
        chunks.append(chunk)

    return chunks if chunks else [source]


# FIM splitting  (AST-aware via tree-sitter, tiêu chí 4 + 5 + 8)
def _middle_has_code(middle: str) -> bool:
    """
    Kiểm tra middle có chứa ít nhất một dòng code thực sự
    (không phải blank hoặc # comment).
    """
    for line in middle.splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            return True
    return False


def _collect_fim_candidates(root, n_lines: int) -> List[Tuple[int, int]]:
    """
    Thu thập tất cả node là ứng viên tốt cho FIM middle:
      - function_definition / async_function_definition (mọi độ sâu)
      - class_definition (mọi độ sâu)
      - decorated_definition (mọi độ sâu)

    Mỗi ứng viên phải thoả:
      prefix_lines ≥ MIN_LINES_SECT,
      node_lines   ≥ MIN_LINES_SECT,
      suffix_lines ≥ MIN_LINES_SECT.

    Trả về list (start_line, end_line) 0-indexed.
    """
    valid: List[Tuple[int, int]] = []

    def _walk(node):
        if node.type in _DEF_NODE_TYPES:
            s = node.start_point[0]
            e = node.end_point[0]
            if (s >= MIN_LINES_SECT
                    and (e - s + 1) >= MIN_LINES_SECT
                    and (n_lines - e - 1) >= MIN_LINES_SECT):
                valid.append((s, e))
            # Recurse vào bên trong để lấy nested def/class
            for child in node.children:
                _walk(child)
        else:
            for child in node.children:
                _walk(child)

    _walk(root)
    return valid


def split_fim_ast(
    source: str,
    max_attempts: int = 20,
) -> Optional[Tuple[str, str, str]]:
    """
    Chia source thành (prefix, middle, suffix) thoả:
      - Mỗi phần ≥ MIN_LINES_SECT dòng
      - middle chứa ít nhất một dòng code thực sự  (tiêu chí 5)
      - Ưu tiên chọn middle là một node AST hoàn chỉnh  (tiêu chí 8)

    Trả về None nếu không tìm được split hợp lệ.
    """
    lines = source.splitlines(keepends=True)
    n     = len(lines)

    if n < MIN_LINES_FILE:
        return None

    # Bước 1: thử candidates từ tree-sitter 
    tree, _ = _ts_parse(source)
    if tree is not None:
        candidates = _collect_fim_candidates(tree.root_node, n)
        if candidates:
            random.shuffle(candidates)
            for start, end in candidates[:max_attempts]:
                prefix = "".join(lines[:start])
                middle = "".join(lines[start:end + 1])
                suffix = "".join(lines[end + 1:])
                if _middle_has_code(middle):
                    return prefix, middle, suffix

    # Bước 2: fallback — random line split 
    return _split_fim_random(source, max_attempts=max_attempts)


def _split_fim_random(
    source: str,
    max_attempts: int = 30,
) -> Optional[Tuple[str, str, str]]:
    """
    Fallback FIM split dựa trên dòng, vẫn đảm bảo tiêu chí (4) và (5).
    """
    lines = source.splitlines(keepends=True)
    n     = len(lines)

    if n < MIN_LINES_FILE:
        return None

    lo_start = MIN_LINES_SECT
    hi_start = n - 2 * MIN_LINES_SECT
    if lo_start > hi_start:
        return None

    for _ in range(max_attempts):
        start = random.randint(lo_start, hi_start)
        max_mid = n - start - MIN_LINES_SECT
        target_mid = max(MIN_LINES_SECT, int(n * random.uniform(0.10, 0.40)))
        mid_len = min(target_mid, max_mid)
        if mid_len < MIN_LINES_SECT:
            continue
        end = start + mid_len
        if (n - end) < MIN_LINES_SECT:
            continue
        prefix = "".join(lines[:start])
        middle = "".join(lines[start:end])
        suffix = "".join(lines[end:])
        if _middle_has_code(middle):
            return prefix, middle, suffix

    return None


# Dependency analysis  (Python AST — tiêu chí 9)
def _py_import_signals(content: str) -> Tuple[Set[str], Set[str]]:
    """
    Phân tích import bằng ast:
      imported_modules: a.b.c  →  {a, b, c, a.b.c, ...}
      imported_symbols: from x import Y  →  {Y, ...}
    """
    mods: Set[str] = set()
    syms: Set[str] = set()
    try:
        tree = ast.parse(content)
    except Exception:
        return mods, syms

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
                mods.update(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod:
                mods.add(mod)
                mods.update(mod.split("."))
            for alias in node.names:
                if alias.name != "*":
                    syms.add(alias.asname or alias.name)
    return mods, syms


def _py_top_definitions(content: str) -> Set[str]:
    """Tên hàm/class/biến top-level định nghĩa trong file."""
    defs: Set[str] = set()
    try:
        tree = ast.parse(content)
    except Exception:
        return defs
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defs.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    defs.add(t.id)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name):
                defs.add(node.target.id)
    return defs


def _py_analyze_source(content: str) -> Tuple[Set[str], Set[str], Set[str]]:
    """
    Parse một lần để lấy đồng thời:
      - imported modules
      - imported symbols
      - top-level definitions
    """
    mods: Set[str] = set()
    syms: Set[str] = set()
    defs: Set[str] = set()

    try:
        tree = ast.parse(content)
    except Exception:
        return mods, syms, defs

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
                mods.update(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod:
                mods.add(mod)
                mods.update(mod.split("."))
            for alias in node.names:
                if alias.name != "*":
                    syms.add(alias.asname or alias.name)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defs.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    defs.add(t.id)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name):
                defs.add(node.target.id)

    return mods, syms, defs


def _score_candidate(
    candidate_path: Path,
    candidate_content: str,
    imported_mods: Set[str],
    imported_syms: Set[str],
    repo_root: Optional[Path],
) -> int:
    """
    Tính mức độ liên quan của file candidate đối với target:
      +6 mỗi symbol được import trực tiếp (from X import Y) xuất hiện trong candidate
      +3 nếu stem của candidate trùng tên module được import
      +4 nếu module path tương đối khớp với imported_mods
    """
    defs = _py_top_definitions(candidate_content)
    if not defs:
        return 0

    score  = 6 * len(defs & imported_syms)
    score += 2 * len(defs & imported_mods)   # ít chắc chắn hơn

    stem = candidate_path.stem
    if stem in imported_mods:
        score += 3

    if repo_root is not None:
        try:
            rel = candidate_path.relative_to(repo_root).with_suffix("")
            mod_name = ".".join(rel.parts)
            if mod_name in imported_mods:
                score += 4
            elif any(mod_name.endswith("." + m) for m in imported_mods if m):
                score += 2
        except Exception:
            pass

    return max(0, score)


def find_dependency_files(
    target_path: Path,
    target_content: str,
    candidates: List[Path],
    max_ctx: Optional[int] = None,
    repo_root: Optional[Path] = None,
) -> List[Path]:
    """
    Chọn file dependency theo mức độ liên quan (giảm dần).
    Không bù ngẫu nhiên các file không liên quan.
    Nếu max_ctx=None, trả toàn bộ file liên quan.
    """
    if not candidates:
        return []

    imported_mods, imported_syms = _py_import_signals(target_content)

    scored: List[Tuple[int, Path]] = []
    for cf in candidates:
        c = read_file(cf)
        if c is None:
            continue
        s = _score_candidate(cf, c, imported_mods, imported_syms, repo_root)
        scored.append((s, cf))

    scored.sort(key=lambda x: x[0], reverse=True)

    dep = [p for s, p in scored if s > 0]
    if max_ctx is None:
        return dep
    return dep[:max_ctx]


@dataclass
class RepoFileRecord:
    path: Path
    rel_path: str
    module_name: str
    source: str
    imported_mods: Set[str]
    imported_syms: Set[str]
    top_defs: Set[str]
    chunks_by_tokens: Dict[int, List[str]]
    compact_soft: str = ""
    compact_aggressive: str = ""


# Format builders
def build_file_level_fim(prefix: str, suffix: str, middle: str) -> str:
    """Stage 1 format: <|fim_prefix|>…<|fim_suffix|>…<|fim_middle|>…<|endoftext|>"""
    return (
        f"{T['fim_prefix']}{prefix}"
        f"{T['fim_suffix']}{suffix}"
        f"{T['fim_middle']}{middle}"
        f"{T['endoftext']}"
    )


def build_repo_level_fim(
    repo_name: str,
    context_files: List[Tuple[str, str]],
    target_rel_path: str,
    prefix: str,
    suffix: str,
    middle: str,
) -> str:
    """
    Stage 2 format:
      <|repo_name|>{repo_name}
      <|file_sep|>{path1}
      {content1}
      …
      <|file_sep|>{target_path}
      <|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>{middle}<|endoftext|>
    """
    parts = [f"{T['repo_name']}{repo_name}\n"]
    for rel_path, content in context_files:
        parts.append(f"{T['file_sep']}{rel_path}\n{content}")
    parts.append(f"{T['file_sep']}{target_rel_path}\n")
    parts.append(
        f"{T['fim_prefix']}{prefix}"
        f"{T['fim_suffix']}{suffix}"
        f"{T['fim_middle']}{middle}"
        f"{T['endoftext']}"
    )
    return "".join(parts)

# Sample generators
def _process_source(raw: str) -> str:
    """Strip top-level comments và normalize blank lines."""
    cleaned = remove_toplevel_comments(raw)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()

def _format_func_signature(node: ast.AST, indent: str = "") -> str:
    """Tạo dòng signature rút gọn cho function/async function."""
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return ""

    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    try:
        args_text = ast.unparse(node.args)
    except Exception:
        args_text = "..."

    ret = ""
    if getattr(node, "returns", None) is not None:
        try:
            ret = f" -> {ast.unparse(node.returns)}"
        except Exception:
            ret = ""

    return f"{indent}{prefix} {node.name}({args_text}){ret}: ...\n"


def _format_class_signature(node: ast.ClassDef) -> str:
    """Tạo dòng signature rút gọn cho class."""
    if not isinstance(node, ast.ClassDef):
        return ""

    if node.bases:
        try:
            bases = ", ".join(ast.unparse(b) for b in node.bases)
        except Exception:
            bases = "..."
        return f"class {node.name}({bases}):\n"

    return f"class {node.name}:\n"


def _compact_python_context(content: str, aggressive: bool = False) -> str:
    """
    Rút gọn context Python để giảm token:
      - Giữ import lines
      - Giữ tên class
      - Thay nội dung function/class-method bằng "..."

    aggressive=True: chỉ giữ import + class/function signatures ngắn nhất.
    """
    try:
        tree = ast.parse(content)
    except Exception:
        # fallback nhẹ: giữ import/class/def line và thêm ...
        kept: List[str] = []
        for ln in content.splitlines():
            s = ln.strip()
            if s.startswith(("import ", "from ")):
                kept.append(ln)
            elif s.startswith("class "):
                kept.append(ln)
            elif s.startswith(("def ", "async def ")):
                kept.append(re.sub(r":\s*$", ": ...", ln))
        return "\n".join(kept).strip()

    imports: List[str] = []
    snippets: List[str] = []

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            try:
                imports.append(ast.get_source_segment(content, node) or "")
            except Exception:
                pass

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            block: List[str] = [_format_class_signature(node)]

            method_count = 0
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    method_count += 1
                    if aggressive and method_count > 5:
                        continue
                    block.append(_format_func_signature(child, indent="    "))

            if len(block) == 1:
                block.append("    ...\n")

            snippets.append("".join(block).rstrip())

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            snippets.append(_format_func_signature(node).rstrip())

    # Nếu không có class/def top-level, giữ import + vài dòng đầu
    if not snippets:
        head = "\n".join(content.splitlines()[: (10 if aggressive else 20)])
        base = "\n".join([x for x in imports if x]).strip()
        if base and head:
            return f"{base}\n{head}".strip()
        return (base or head).strip()

    out_parts: List[str] = []
    if imports:
        out_parts.append("\n".join(x for x in imports if x).strip())
    out_parts.append("\n\n".join(x for x in snippets if x).strip())
    return "\n\n".join(p for p in out_parts if p).strip()


def build_repo_index(
    files: List[Path],
    repo_path: Path,
    tokenizer: Tokenizer,
) -> List[RepoFileRecord]:
    """
    Tiền xử lý toàn bộ file trong repo một lần để giảm IO/AST/token work lặp lại:
      - đọc + clean source
      - phân tích imports/defs
      - pre-chunk cho 1024 và 2048
    """
    records: List[RepoFileRecord] = []

    for fpath in files:
        raw = read_file(fpath)
        if not raw:
            continue

        source = _process_source(raw)
        if not source:
            continue

        imported_mods, imported_syms, top_defs = _py_analyze_source(source)
        rel = fpath.relative_to(repo_path)

        records.append(
            RepoFileRecord(
                path=fpath,
                rel_path=str(rel),
                module_name=".".join(rel.with_suffix("").parts),
                source=source,
                imported_mods=imported_mods,
                imported_syms=imported_syms,
                top_defs=top_defs,
                chunks_by_tokens={
                    1024: chunk_file_by_definitions(source, tokenizer, 1024),
                    2048: chunk_file_by_definitions(source, tokenizer, 2048),
                },
            )
        )

    return records


def _score_candidate_record(
    candidate: RepoFileRecord,
    imported_mods: Set[str],
    imported_syms: Set[str],
) -> int:
    """Scoring dependency dựa trên index đã precompute."""
    defs = candidate.top_defs
    if not defs:
        return 0

    score = 6 * len(defs & imported_syms)
    score += 2 * len(defs & imported_mods)

    if candidate.path.stem in imported_mods:
        score += 3

    mod_name = candidate.module_name
    if mod_name in imported_mods:
        score += 4
    elif any(mod_name.endswith("." + m) for m in imported_mods if m):
        score += 2

    return max(0, score)


def find_dependency_records(
    target: RepoFileRecord,
    candidates: List[RepoFileRecord],
    max_ctx: Optional[int] = None,
) -> List[RepoFileRecord]:
    """Chọn dependency records theo điểm liên quan, không random fill."""
    if not candidates:
        return []

    scored: List[Tuple[int, RepoFileRecord]] = []
    for cand in candidates:
        s = _score_candidate_record(cand, target.imported_mods, target.imported_syms)
        scored.append((s, cand))

    scored.sort(key=lambda x: x[0], reverse=True)
    dep = [rec for s, rec in scored if s > 0]
    if max_ctx is None:
        return dep
    return dep[:max_ctx]


def _fit_repo_text_with_budget(
    repo_name: str,
    target_rel_path: str,
    prefix: str,
    suffix: str,
    middle: str,
    deps: List[RepoFileRecord],
    tokenizer: Tokenizer,
    max_tokens: int,
) -> Optional[str]:
    """
    Fit text vào token budget với số lần count tối thiểu:
      1) full context
      2) compact nhẹ
      3) compact mạnh
      4) binary search số context files giữ lại
    """
    full_ctx = [(d.rel_path, d.source) for d in deps]
    text = build_repo_level_fim(
        repo_name=repo_name,
        context_files=full_ctx,
        target_rel_path=target_rel_path,
        prefix=prefix,
        suffix=suffix,
        middle=middle,
    )
    if tokenizer.count(text) <= max_tokens:
        return text

    if not deps:
        return None

    soft_ctx: List[Tuple[str, str]] = []
    for d in deps:
        if not d.compact_soft:
            d.compact_soft = _compact_python_context(d.source, aggressive=False)
        soft_ctx.append((d.rel_path, d.compact_soft))

    text = build_repo_level_fim(
        repo_name=repo_name,
        context_files=soft_ctx,
        target_rel_path=target_rel_path,
        prefix=prefix,
        suffix=suffix,
        middle=middle,
    )
    if tokenizer.count(text) <= max_tokens:
        return text

    hard_ctx: List[Tuple[str, str]] = []
    for d in deps:
        if not d.compact_aggressive:
            d.compact_aggressive = _compact_python_context(d.source, aggressive=True)
        hard_ctx.append((d.rel_path, d.compact_aggressive))

    text = build_repo_level_fim(
        repo_name=repo_name,
        context_files=hard_ctx,
        target_rel_path=target_rel_path,
        prefix=prefix,
        suffix=suffix,
        middle=middle,
    )
    if tokenizer.count(text) <= max_tokens:
        return text

    # Last resort: binary search số context files thay vì pop từng cái.
    lo, hi = 0, len(hard_ctx)
    best_text: Optional[str] = None

    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = build_repo_level_fim(
            repo_name=repo_name,
            context_files=hard_ctx[:mid],
            target_rel_path=target_rel_path,
            prefix=prefix,
            suffix=suffix,
            middle=middle,
        )
        if tokenizer.count(candidate) <= max_tokens:
            best_text = candidate
            lo = mid + 1
        else:
            hi = mid - 1

    return best_text


def generate_file_samples(
    records: List[RepoFileRecord],
    tokenizer: Tokenizer,
    max_tokens: int,
) -> List[Dict]:
    """
        Với mỗi Python file:
      1. Xóa top-level comments.
      2. Chia thành chunks theo ranh giới def/class nếu quá dài.
            3. Với mỗi chunk: tạo 1 FIM sample (AST-aware split).
    """
    samples: List[Dict] = []

    for rec in records:
        chunks = rec.chunks_by_tokens.get(max_tokens)
        if chunks is None:
            chunks = chunk_file_by_definitions(rec.source, tokenizer, max_tokens)
        seen_middles: Set[str] = set()

        for chunk in chunks:

            result = split_fim_ast(chunk)
            if result is None:
                continue

            prefix, middle, suffix = result

            # Bỏ qua nếu middle trùng với sample trước (dedup trong file)
            mid_sig = middle.strip()[:120]
            if mid_sig in seen_middles:
                continue
            seen_middles.add(mid_sig)

            text = build_file_level_fim(prefix, suffix, middle)
            if tokenizer.count(text) <= max_tokens:
                samples.append({"text": text})

    return samples

def generate_repo_samples(
    repo_name: str,
    records: List[RepoFileRecord],
    tokenizer: Tokenizer,
    max_tokens: int,
) -> List[Dict]:
    """
    Repo-level: duyệt toàn bộ file/chunk làm target để tối đa độ bao phủ.
      1. Mỗi file target được xử lý thành source sạch và chia chunk nếu cần.
      2. Mỗi chunk target sinh 1 sample FIM.
      3. Context lấy theo dependency thực sự (không random fill).
      4. Nếu vượt token budget: rút gọn context, cuối cùng mới bỏ bớt context.
    """
    if len(records) < 2:
        return []

    samples: List[Dict] = []

    for target in records:
        chunks = target.chunks_by_tokens.get(max_tokens)
        if chunks is None:
            chunks = chunk_file_by_definitions(target.source, tokenizer, max_tokens)
        target_rel = target.rel_path

        # Context dependency được tính theo full target source
        others = [r for r in records if r.path != target.path]
        dep_records = find_dependency_records(
            target=target,
            candidates=others,
            max_ctx=None,
        )

        seen_middles: Set[str] = set()
        for chunk in chunks:
            result = split_fim_ast(chunk)
            if result is None:
                continue

            prefix, middle, suffix = result
            mid_sig = middle.strip()[:120]
            if mid_sig in seen_middles:
                continue
            seen_middles.add(mid_sig)

            text = _fit_repo_text_with_budget(
                repo_name=repo_name,
                target_rel_path=target_rel,
                prefix=prefix,
                suffix=suffix,
                middle=middle,
                deps=dep_records,
                tokenizer=tokenizer,
                max_tokens=max_tokens,
            )

            if text is not None:
                samples.append({"text": text})

    return samples


ALL_TARGETS = ("file_1024", "file_2048", "repo_1024", "repo_2048")


def _process_one_repo_task(
    task: Tuple[str, str, str, bool, Tuple[str, ...]]
) -> Dict[str, Any]:
    """
    Worker cho ProcessPool: xử lý trọn 1 repo và trả về 4 tập sample.
    """
    repo_name, repo_path_str, tokenizer_name, prefer_tiktoken, targets = task
    repo_path = Path(repo_path_str)

    tokenizer = Tokenizer(tokenizer_name, prefer_tiktoken=prefer_tiktoken)
    files = collect_files(repo_path)
    if not files:
        return {key: [] for key in ALL_TARGETS}

    records = build_repo_index(files, repo_path, tokenizer)
    if not records:
        return {key: [] for key in ALL_TARGETS}

    result = {key: [] for key in ALL_TARGETS}
    target_set = set(targets)
    if "file_1024" in target_set:
        result["file_1024"] = generate_file_samples(records, tokenizer, 1024)
    if "file_2048" in target_set:
        result["file_2048"] = generate_file_samples(records, tokenizer, 2048)
    if "repo_1024" in target_set:
        result["repo_1024"] = generate_repo_samples(repo_name, records, tokenizer, 1024)
    if "repo_2048" in target_set:
        result["repo_2048"] = generate_repo_samples(repo_name, records, tokenizer, 2048)
    return result


# Writer
def write_jsonl(path: Path, records: List[Dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[write] {path}  ({len(records):,} samples)")


# Main
def parse_args():
    p = argparse.ArgumentParser(
        description="Prepare Python FIM training data for Qwen2.5-Coder EAGLE-3"
    )
    p.add_argument("--repo_list",          type=str, default="valid_repo_list.json")
    p.add_argument("--output_dir",         type=str, default="./fim_data")
    p.add_argument("--repos_dir",          type=str, default="./repos")
    p.add_argument("--tokenizer",          type=str,
                   default="Qwen/Qwen2.5-Coder-7B",
                   help="HF model name hoặc path; fallback về tiktoken")
    p.add_argument("--prefer_tiktoken",    action="store_true",
                   help="Ưu tiên tiktoken (nhanh hơn), bỏ qua HF tokenizer")
    p.add_argument("--max_workers",        type=int, default=4,
                   help="Số luồng git clone song song")
    p.add_argument("--process_workers",    type=int, default=4,
                   help="Số process xử lý repo song song (CPU-bound)")
    p.add_argument("--seed",               type=int, default=42)
    p.add_argument("--skip_clone",         action="store_true",
                   help="Bỏ qua bước clone (repos đã có sẵn)")
    p.add_argument("--max_repos",          type=int, default=None,
                   help="Giới hạn số repo (dùng để test)")
    p.add_argument(
        "--targets",
        nargs="+",
        choices=list(ALL_TARGETS),
        default=list(ALL_TARGETS),
        help="Chọn đúng tập output cần sinh",
    )
    return p.parse_args()

def main():
    args = parse_args()
    random.seed(args.seed)

    output_dir = Path(args.output_dir)
    repos_dir  = Path(args.repos_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = set(args.targets)

    # Load repo list 
    with open(args.repo_list, "r", encoding="utf-8") as f:
        repo_list = json.load(f)
    if args.max_repos:
        repo_list = repo_list[:args.max_repos]
    print(f"[info] {len(repo_list)} repos to process")

    # Clone
    if args.skip_clone:
        cloned: List[Tuple[str, Path]] = []
        for repo in repo_list:
            safe = re.sub(r"[^a-zA-Z0-9_.-]", "_", repo["name"])
            dest = repos_dir / safe
            if dest.exists():
                cloned.append((repo["name"], dest))
        print(f"[info] Found {len(cloned)} local repos (--skip_clone)")
    else:
        cloned = clone_repos(repo_list, repos_dir, max_workers=args.max_workers)
    print(f"[info] {len(cloned)} repos available for processing")

    # Accumulators
    file_1024: List[Dict] = []
    file_2048: List[Dict] = []
    repo_1024: List[Dict] = []
    repo_2048: List[Dict] = []

    # Process repos
    if args.process_workers > 1:
        tasks = [
            (repo_name, str(repo_path), args.tokenizer, args.prefer_tiktoken, tuple(args.targets))
            for repo_name, repo_path in cloned
        ]
        with ProcessPoolExecutor(max_workers=args.process_workers) as pool:
            futs = {pool.submit(_process_one_repo_task, t): t[0] for t in tasks}
            for fut in tqdm(as_completed(futs), total=len(futs), desc="Processing repos"):
                try:
                    rec = fut.result()
                except Exception as exc:
                    print(f"[skip] Failed processing repo {futs[fut]}: {exc}")
                    continue
                file_1024.extend(rec["file_1024"])
                file_2048.extend(rec["file_2048"])
                repo_1024.extend(rec["repo_1024"])
                repo_2048.extend(rec["repo_2048"])
    else:
        tokenizer = Tokenizer(args.tokenizer, prefer_tiktoken=args.prefer_tiktoken)
        for repo_name, repo_path in tqdm(cloned, desc="Processing repos"):
            files = collect_files(repo_path)
            if not files:
                continue

            records = build_repo_index(files, repo_path, tokenizer)
            if len(records) < 1:
                continue

            if "file_1024" in targets:
                file_1024.extend(generate_file_samples(records, tokenizer, 1024))
            if "file_2048" in targets:
                file_2048.extend(generate_file_samples(records, tokenizer, 2048))
            if "repo_1024" in targets:
                repo_1024.extend(generate_repo_samples(repo_name, records, tokenizer, 1024))
            if "repo_2048" in targets:
                repo_2048.extend(generate_repo_samples(repo_name, records, tokenizer, 2048))

    # Shuffle & write
    for lst in (file_1024, file_2048, repo_1024, repo_2048):
        random.shuffle(lst)

    if "file_1024" in targets:
        write_jsonl(output_dir / "train_file_1024.jsonl", file_1024)
    if "file_2048" in targets:
        write_jsonl(output_dir / "train_file_2048.jsonl", file_2048)
    if "repo_1024" in targets:
        write_jsonl(output_dir / "train_repo_1024.jsonl", repo_1024)
    if "repo_2048" in targets:
        write_jsonl(output_dir / "train_repo_2048.jsonl", repo_2048)

    # Summary
    summary = {
        "repos_processed": len(cloned),
        "file_level":  {"max_1024": len(file_1024), "max_2048": len(file_2048)},
        "repo_level":  {"max_1024": len(repo_1024), "max_2048": len(repo_2048)},
        "targets": sorted(targets),
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"\nOutputs in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
