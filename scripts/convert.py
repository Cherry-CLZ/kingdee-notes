#!/usr/bin/env python3
"""Convert Kingdee Cloud community articles (JSON) into a Markdown repository.

Zero third-party dependencies: only the Python standard library is used.

Usage:
    python scripts/convert.py                     # uses default paths
    python scripts/convert.py --input DATA.json --out REPO_DIR

The converter is deliberately non-destructive: existing output files are never
overwritten. Pass ``--force`` to explicitly regenerate them.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

SITE_BASE = "https://vip.kingdee.com"
CRAWL_DATE = "2026-11-30"
DEFAULT_AUTHOR = "abstract"

# Tags whose subtree carries no article content.
SKIP_TAGS = {
    "script", "style", "iframe", "video", "audio", "svg", "canvas",
    "nav", "footer", "header", "aside", "form", "button", "input",
    "select", "textarea", "object", "embed", "noscript",
}

# HTML void elements (no closing tag / no children).
VOID_TAGS = {
    "br", "img", "hr", "input", "meta", "link", "area", "base", "col",
    "embed", "source", "track", "wbr",
}

# Block-level tags that terminate an open <p>.
BLOCK_TAGS = {
    "p", "div", "section", "article", "blockquote", "pre", "hr",
    "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "li", "table",
}

# Class/id substrings that mark community chrome rather than article body.
NOISE_HINTS = (
    "advert", "banner", "sidebar", "footer", "navbar", "share-bar",
    "comment-list", "recommend-list",
)

# Language aliases for fenced code blocks (GitHub-flavoured Markdown).
LANGUAGE_ALIASES = {
    "c#": "csharp", "cs": "csharp", "c++": "cpp", "js": "javascript",
    "py": "python", "plaintext": "text", "plain": "text", "text": "text",
}

# Tag inference rules: (tag, keywords). Scored over title (x3) + body.
TAG_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("WebAPI", ("webapi", "web api", "接口", "api", "json报文")),
    ("插件开发", ("插件", "plugin", "服务插件", "列表插件", "表单插件", "校验器")),
    ("SQL", ("sql", "select ", "insert ", "update ", "触发器", "存储过程", "数据库")),
    ("报表", ("报表", "账表", "动态报表", "汇总卡片")),
    ("定时器", ("定时器", "定时", "schedule", "调度", "自动执行")),
    ("物料", ("物料", "物料分组", "条码", "barcode")),
    ("库存", ("库存", "仓库", "出库", "入库", "盘点", "即时库存")),
    ("审核下推", ("审核", "下推", "提交")),
    ("BOS", ("bos", "元数据", "布局", "控件", "字段", "单据体", "页签", "基础资料")),
    ("Python", ("python",)),
    ("前端", ("前端", "javascript", "html", "vue", "监听", "页面控件")),
    ("对接集成", ("对接", "第三方", "钉钉", "宜搭", "officeweb", "kkfileview")),
    ("二开实践", ("二开", "实践", "自定义", "案例", "开发笔记")),
)

Node = Dict[str, Any]


def normalize_language(raw: str) -> str:
    """Normalise an editor-specific language token to a GFM fence info string."""
    token = raw.strip().lower()
    return LANGUAGE_ALIASES.get(token, token)


class ArticleHTMLParser(HTMLParser):
    """Parse article HTML into a small tolerant tree of dict nodes."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root: Node = {"tag": "#root", "attrs": {}, "children": []}
        self._stack: List[Node] = [self.root]
        self._skip_depth = 0

    @staticmethod
    def _pop(stack: List[Node]) -> None:
        if len(stack) > 1:
            stack.pop()

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        tag = tag.lower()
        if tag in SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return

        # A new <li> implicitly closes the current <li> at the same level.
        if tag == "li" and self._stack[-1]["tag"] == "li":
            self._pop(self._stack)

        # Block tags implicitly close an open paragraph.
        if tag in BLOCK_TAGS:
            while len(self._stack) > 1 and self._stack[-1]["tag"] == "p":
                self._pop(self._stack)

        attr_map = {k.lower(): (v or "") for k, v in attrs}
        node: Node = {"tag": tag, "attrs": attr_map, "children": []}
        self._stack[-1]["children"].append(node)
        if tag not in VOID_TAGS:
            self._stack.append(node)

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag.lower() not in VOID_TAGS and not self._skip_depth:
            self._pop(self._stack)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        # Tolerant close: remove the nearest matching ancestor, if any.
        for index in range(len(self._stack) - 1, 0, -1):
            if self._stack[index]["tag"] == tag:
                del self._stack[index:]
                return

    def handle_data(self, data: str) -> None:
        if not self._skip_depth and data:
            self._stack[-1]["children"].append(data)


def is_noise(node: Node) -> bool:
    """Return True for chrome nodes (ads / navigation / footer remnants)."""
    marker = (node["attrs"].get("class", "") + " " + node["attrs"].get("id", "")).lower()
    return any(hint in marker for hint in NOISE_HINTS)


def plain_text(node: Any) -> str:
    """Extract literal text from a subtree, using newlines only for <br>."""
    if isinstance(node, str):
        return node
    if node["tag"] in SKIP_TAGS or is_noise(node):
        return ""
    if node["tag"] == "br":
        return "\n"
    return "".join(plain_text(child) for child in node["children"])


def code_language(pre_node: Node) -> str:
    """Read the language hint from <code class=...> or <pre class="brush:...">."""
    code_node: Optional[Node] = None
    for child in pre_node["children"]:
        if isinstance(child, dict) and child["tag"] == "code":
            code_node = child
            break
    target = code_node or pre_node
    classes = target["attrs"].get("class", "")
    match = re.search(r"language-([\w+#.-]+)", classes, re.I)
    if not match:
        match = re.search(r"brush:\s*([\w+#.-]+)", classes, re.I)
    return normalize_language(match.group(1)) if match else ""


class MarkdownRenderer:
    """Render the parsed tree to Markdown, protecting code blocks from cleanup."""

    def __init__(self) -> None:
        self._protected: List[str] = []

    def _protect(self, text: str) -> str:
        token = f"@@PROTECTED_{len(self._protected)}@@"
        self._protected.append(text)
        return token

    def render(self, node: Any, in_list_item: bool = False) -> str:
        """Render one node (or text fragment) into a Markdown string."""
        if isinstance(node, str):
            return node

        tag = node["tag"]
        if tag == "#root":
            return self.render_children(node, in_list_item)

        if tag in SKIP_TAGS or is_noise(node):
            return ""

        inner = self.render_children(node, in_list_item or tag in ("li", "p"))

        if tag == "br":
            return self._protect("  \n")
        if tag == "img":
            src = node["attrs"].get("src", "").strip()
            alt = node["attrs"].get("alt", "").strip().replace("]", "\\]")
            if src.startswith("//"):
                src = "https:" + src
            elif src.startswith("/"):
                src = SITE_BASE + src
            return f"![{alt}]({src})" if src else ""
        if tag == "hr":
            return "\n\n---\n\n"
        if tag == "span":
            return inner
        if tag in ("strong", "b"):
            return f"**{inner}**" if inner.strip() else inner
        if tag in ("em", "i"):
            return f"*{inner}*" if inner.strip() else inner
        if tag == "code":
            # Inline code (the only one in the corpus) uses backticks.
            return f"`{inner}`" if "\n" not in inner else inner
        if tag == "a":
            href = node["attrs"].get("href", "").strip()
            if not href:
                return inner
            return f"[{inner}]({href})" if inner.strip() else href
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            level = int(tag[1])
            heading = inner.strip().replace("\n", " ")
            return f"\n\n{'#' * level} {heading}\n\n" if heading else "\n\n"
        if tag == "pre":
            language = code_language(node)
            code = plain_text(node).replace("\xa0", " ").replace("\u200b", "")
            lines = [line.rstrip() for line in code.split("\n")]
            while lines and not lines[0].strip():
                lines.pop(0)
            while lines and not lines[-1].strip():
                lines.pop()
            fence = f"```{language}\n" + "\n".join(lines) + "\n```"
            return "\n\n" + self._protect(fence) + "\n\n"
        if tag == "p":
            body = inner.strip()
            if not body:
                return "\n\n" if not in_list_item else "\n"
            return ("\n" if in_list_item else "\n\n") + body + ("\n" if in_list_item else "\n\n")
        if tag in ("ul", "ol"):
            return self.render_list(node, in_list_item)
        if tag == "li":
            return "- " + inner.strip()
        if tag in ("div", "section", "article", "table", "tr", "td", "th"):
            return inner
        return inner

    def render_children(self, node: Node, in_list_item: bool) -> str:
        return "".join(self.render(child, in_list_item) for child in node["children"])

    def render_list(self, node: Node, in_list_item: bool) -> str:
        """Render a list, keeping nested lists correctly indented under their item."""
        ordered = node["tag"] == "ol"
        lines: List[str] = []
        number = 0
        for child in node["children"]:
            if not isinstance(child, dict) or child["tag"] != "li":
                continue
            number += 1
            marker = f"{number}. " if ordered else "- "
            main_parts: List[str] = []
            nested_parts: List[str] = []
            for item_child in child["children"]:
                if isinstance(item_child, dict) and item_child["tag"] in ("ul", "ol"):
                    nested_parts.append(self.render(item_child, True).strip())
                else:
                    main_parts.append(self.render(item_child, True))

            content = "".join(main_parts).strip()
            content = re.sub(r"\n{2,}", "\n", content)
            # A code block must start on its own line, never after the list marker.
            content = re.sub(r"^\s*(@@PROTECTED_\d+@@)", r"\n\1", content)
            continuation = " " * len(marker)
            content = content.replace("\n", "\n" + continuation)
            lines.append(marker + content)

            for nested in nested_parts:
                if nested:
                    indented = "\n".join(continuation + line for line in nested.split("\n"))
                    lines.append(indented)

        if not lines:
            return "\n\n"
        prefix = "\n" if in_list_item else "\n\n"
        suffix = "\n" if in_list_item else "\n\n"
        return prefix + "\n".join(lines) + suffix

    def finish(self, markdown: str) -> str:
        """Collapse stray blank lines, then restore protected code/break tokens."""
        markdown = markdown.replace("\xa0", " ").replace("\u200b", "")
        markdown = re.sub(r"[ \t]+\n", "\n", markdown)
        markdown = re.sub(r"\n{3,}", "\n\n", markdown)
        for index, text in enumerate(self._protected):
            token = f"@@PROTECTED_{index}@@"
            # When a code block sits on its own (possibly indented) line inside
            # a list item, indent every fence line to keep it nested correctly.
            anchored = re.compile(r"(?m)^([ \t]*)" + re.escape(token) + r"[ \t]*$")

            def replace_anchored(match: "re.Match[str]", replacement: str = text) -> str:
                indent = match.group(1)
                if replacement.startswith("```"):
                    return "\n".join(
                        indent + line if line else line for line in replacement.split("\n")
                    )
                return replacement

            markdown = anchored.sub(replace_anchored, markdown)
            # Inline tokens (hard line breaks) have no line anchor.
            markdown = markdown.replace(token, text)
        return markdown.strip() + "\n"


def html_to_markdown(html: str) -> str:
    """Convert one article body from HTML to Markdown."""
    parser = ArticleHTMLParser()
    parser.feed(html)
    parser.close()
    renderer = MarkdownRenderer()
    return renderer.finish(renderer.render(parser.root))


def safe_filename(title: str, max_len: int = 40) -> str:
    """Build a Windows/Linux-safe filename fragment from an article title."""
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]', "", title)
    cleaned = re.sub(r"\s+", "-", cleaned.strip())
    cleaned = re.sub(r"\.+$", "", cleaned).strip(" .-")
    return (cleaned[:max_len] or "untitled").rstrip(" .-")


def yaml_scalar(value: str) -> str:
    """Quote a string as a YAML double-quoted scalar."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    escaped = escaped.replace("\n", "\\n").replace("\r", "\\r")
    return f'"{escaped}"'


def infer_tags(title: str, body_text: str) -> List[str]:
    """Infer 2-4 tags from title/body keywords, always including the product tag."""
    haystack = (title * 3 + "\n" + body_text).lower()
    scored: List[Tuple[int, str]] = []
    for tag, keywords in TAG_RULES:
        score = sum(haystack.count(keyword) for keyword in keywords)
        if score:
            scored.append((score, tag))
    scored.sort(key=lambda item: (-item[0], item[1]))
    tags = ["金蝶云星空"]
    for _, tag in scored:
        if tag not in tags and len(tags) < 4:
            tags.append(tag)
    for fallback in ("二开实践", "学习笔记"):
        if len(tags) >= 2:
            break
        if fallback not in tags:
            tags.append(fallback)
    return tags[:4]


def plain_summary(article: Dict[str, Any]) -> str:
    """Return the provided summary, or derive a one-liner from the article body."""
    summary = re.sub(r"\s+", " ", article.get("summary", "")).strip()
    if summary:
        return summary
    parser = ArticleHTMLParser()
    parser.feed(article.get("content", ""))
    parser.close()
    for child in parser.root["children"]:
        if isinstance(child, dict) and child["tag"] == "p":
            text = re.sub(r"\s+", " ", plain_text(child).replace("\xa0", " ")).strip()
            if text:
                return text
    text = re.sub(r"\s+", " ", plain_text(parser.root).replace("\xa0", " ")).strip()
    return text


def article_date(article: Dict[str, Any]) -> dt.date:
    """Convert the article's epoch-millisecond createdAt to a local date."""
    return dt.datetime.fromtimestamp(int(article["createdAt"]) / 1000).date()


def build_articles(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Prepare article records with dates, relative paths, tags and Markdown body."""
    prepared: List[Dict[str, Any]] = []
    used_paths: set[str] = set()
    for article in data["articles"]:
        date = article_date(article)
        stem = f"{date.strftime('%Y%m%d')}-{safe_filename(article['title'])}"
        relative = Path("posts") / str(date.year) / f"{stem}.md"
        if relative.as_posix() in used_paths:
            suffix = 2
            while (Path(relative.parent) / f"{stem}-{suffix}.md").as_posix() in used_paths:
                suffix += 1
            relative = Path(relative.parent) / f"{stem}-{suffix}.md"
        used_paths.add(relative.as_posix())

        markdown = html_to_markdown(article.get("content", ""))
        body_text = plain_text(_parse_tree(article.get("content", "")))
        prepared.append({
            "id": article["id"],
            "title": article["title"],
            "url": article["url"],
            "date": date,
            "relative_path": relative.as_posix(),
            "summary": plain_summary(article),
            "tags": infer_tags(article["title"], body_text),
            "markdown": markdown,
        })
    prepared.sort(key=lambda item: (item["date"], item["id"]), reverse=True)
    return prepared


def _parse_tree(html: str) -> Node:
    """Parse HTML into a tree for plain-text extraction."""
    parser = ArticleHTMLParser()
    parser.feed(html)
    parser.close()
    return parser.root


def render_frontmatter(article: Dict[str, Any]) -> str:
    """Build the YAML frontmatter block for an article."""
    tags = ", ".join(yaml_scalar(tag) for tag in article["tags"])
    lines = [
        "---",
        f"title: {yaml_scalar(article['title'])}",
        f"date: {article['date'].isoformat()}",
        f"source: {yaml_scalar(article['url'])}",
        f"author: {DEFAULT_AUTHOR}",
        f"tags: [{tags}]",
        "---",
        "",
    ]
    return "\n".join(lines)


def render_readme(articles: List[Dict[str, Any]], source_name: str) -> str:
    """Build the repository README with the full descending article index."""
    lines = [
        "# 金蝶云社区文章笔记库",
        "",
        "本仓库收录金蝶云社区（vip.kingdee.com）的 49 篇技术文章，以 Markdown 形式保存，"
        "方便本地检索、阅读与版本管理。内容由 HTML 自动转换而来，忠实保留原文，未做改写或润色。",
        "",
        "## 数据来源",
        "",
        f"- 原始数据：`{source_name}`（49 篇，含正文 HTML）",
        f"- 来源站点：{SITE_BASE}",
        f"- 抓取日期：{CRAWL_DATE}",
        "- 作者字段统一标记为 `abstract`（原始数据中未提供作者信息）",
        "- 转换工具：`scripts/convert.py`（Python 标准库实现，零第三方依赖）",
        "",
        "## 目录结构",
        "",
        "```text",
        "posts/",
        "├── 2018/    # 按文章创建年份分组",
        "├── 2024/",
        "├── 2025/",
        "└── 2026/",
        "```",
        "",
        "## 文章索引",
        "",
        "按发布日期倒序排列；标题链接到本地 Markdown 文件，「原文」链接到金蝶云社区。",
        "",
        "| 日期 | 标题 | 原文 | 摘要 |",
        "| --- | --- | --- | --- |",
    ]
    for article in articles:
        title = article["title"].replace("|", "\\|").replace("[", "\\[").replace("]", "\\]")
        summary = article["summary"].replace("|", "\\|").replace("\n", " ")
        if len(summary) > 90:
            summary = summary[:90].rstrip() + "…"
        lines.append(
            f"| {article['date'].isoformat()} | [{title}]({article['relative_path']}) "
            f"| [原文]({article['url']}) | {summary} |"
        )
    lines.extend([
        "",
        "## 重新生成",
        "",
        "```bash",
        "python scripts/convert.py --input ../_articles_full.json --out .",
        "```",
        "",
        "脚本默认跳过已存在的目标文件，避免覆盖手工修改；如需强制重建请加 `--force`。",
        "",
    ])
    return "\n".join(lines)


def write_file(path: Path, content: str, force: bool) -> str:
    """Write a file only when absent (or when --force is given)."""
    existed = path.exists()
    if existed and not force:
        return "SKIP"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")
    return "OVERWRITE" if existed else "WRITE"


def quality_check(repo: Path, articles: List[Dict[str, Any]], data: Dict[str, Any]) -> List[str]:
    """Run post-conversion consistency checks and return human-readable results."""
    results: List[str] = []

    def check(label: str, passed: bool, detail: str) -> None:
        results.append(f"[{'PASS' if passed else 'FAIL'}] {label}: {detail}")

    check("文章总数", len(articles) == data.get("count", 49),
          f"源数据 {data.get('count')} 篇，准备 {len(articles)} 篇")

    source_pre = sum(len(re.findall(r"<pre\b", item.get("content", ""), re.I))
                     for item in data["articles"])
    fence_line = re.compile(r"^[ \t]*(?:\d+\.[ \t]+)?```[^\n]*$", re.M)
    output_fences = sum(len(fence_line.findall(item["markdown"])) // 2
                        for item in articles)
    check("代码块保留", source_pre == output_fences,
          f"源 <pre> {source_pre} 处，输出 fenced code block {output_fences} 处")

    missing = [a["relative_path"] for a in articles if not (repo / a["relative_path"]).is_file()]
    check("文章文件落盘", not missing,
          f"缺失 {len(missing)} 个" if missing else f"{len(articles)} 个文件全部存在")

    readme_path = repo / "README.md"
    readme = readme_path.read_text(encoding="utf-8") if readme_path.is_file() else ""
    rows = [line for line in readme.splitlines() if re.match(r"^\| \d{4}-\d{2}-\d{2} \|", line)]
    check("README 索引行数", len(rows) == len(articles),
          f"{len(rows)} 行（应为 {len(articles)} 行）")

    bad_links = []
    for article in articles:
        link = f"({article['relative_path']})"
        if link not in readme:
            bad_links.append(article["relative_path"])
    check("README 链接有效性", not bad_links,
          f"失效 {len(bad_links)} 条" if bad_links else "全部指向存在的文章文件")

    order = [line[2:12] for line in rows]
    check("README 日期倒序", order == sorted(order, reverse=True),
          "已按日期倒序" if order == sorted(order, reverse=True) else "顺序异常")

    return results


def main(argv: Optional[List[str]] = None) -> int:
    repo = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=repo.parent / "_articles_full.json",
                        help="Path to _articles_full.json")
    parser.add_argument("--out", type=Path, default=repo, help="Repository root directory")
    parser.add_argument("--force", action="store_true", help="Overwrite existing output files")
    args = parser.parse_args(argv)

    source_path = args.input.resolve()
    if not source_path.is_file():
        print(f"ERROR: input file not found: {source_path}", file=sys.stderr)
        return 2
    data = json.loads(source_path.read_text(encoding="utf-8"))
    articles = build_articles(data)

    written = 0
    for article in articles:
        target = args.out / article["relative_path"]
        result = write_file(target, render_frontmatter(article) + article["markdown"], args.force)
        if result in ("WRITE", "OVERWRITE"):
            written += 1

    readme_result = write_file(args.out / "README.md", render_readme(articles, source_path.name),
                               args.force)
    print(f"Input : {source_path}")
    print(f"Output: {args.out.resolve()}")
    print(f"Articles written: {written}/{len(articles)}; README: {readme_result}")

    print("\nQuality checks:")
    results = quality_check(args.out, articles, data)
    for line in results:
        print("  " + line)
    if any(line.startswith("[FAIL]") for line in results):
        print("\nRESULT: IS_PASS: NO")
        return 1
    print("\nRESULT: IS_PASS: YES")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
