"""Remove comments from JavaScript modules (and from <script type="module"> blocks and HTML comments of pages).

A small tokenizer: string literals ('', "", template literals with nested ${...}), regular-expression literals (decided
from the previous significant token) and comments. Lines that held only a comment are dropped; trailing blanks after a
removed comment are trimmed. Code is otherwise untouched."""
import re

_REGEX_PREV = set("(,=:[!&|?{};+-*%<>~^") | {""}
_KEYWORDS_BEFORE_REGEX = {"return", "typeof", "instanceof", "in", "of", "new", "delete", "void", "throw", "case", "do", "else", "yield", "await"}
MARK = "\u0000"


def strip_js(src: str) -> str:
    out, i, n = [], 0, len(src)
    prev = ""                    # last significant char (or keyword) outside comments/whitespace
    stack = []                   # template-literal nesting: brace depth at which each ${ was opened
    depth = 0

    def last_word():
        m = re.search(r"([A-Za-z_$][\w$]*)\s*$", "".join(out[-40:]))
        return m.group(1) if m else None

    def read_template(i):
        """from just after a backtick (or a closing } of ${}) to the end of the template chunk."""
        j = i
        while j < n:
            ch = src[j]
            if ch == "\\": j += 2; continue
            if ch == "`": return j + 1, False
            if ch == "$" and j + 1 < n and src[j + 1] == "{": return j + 2, True
            j += 1
        raise ValueError("unterminated template literal")

    while i < n:
        ch = src[i]
        if ch in "\"'":
            j = i + 1
            while src[j] != ch:
                j += 2 if src[j] == "\\" else 1
            out.append(src[i:j + 1]); i = j + 1; prev = ch; continue
        if ch == "`":
            j, opened = read_template(i + 1)
            out.append(src[i:j]); i = j
            if opened: stack.append(depth); depth += 1
            prev = "`"; continue
        if ch == "}" and stack and depth - 1 == stack[-1]:
            depth -= 1; stack.pop()
            j, opened = read_template(i + 1)
            out.append(src[i:j]); i = j
            if opened: stack.append(depth); depth += 1
            prev = "`"; continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i); j = n if j < 0 else j
            out.append(MARK); i = j; continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            j = src.index("*/", i + 2) + 2
            out.append(MARK); i = j; continue
        if ch == "/":
            w = last_word()
            is_regex = prev in _REGEX_PREV or (prev == "w" and w in _KEYWORDS_BEFORE_REGEX)
            if is_regex:
                j, in_cls = i + 1, False
                while True:
                    c = src[j]
                    if c == "\\": j += 2; continue
                    if c == "[": in_cls = True
                    elif c == "]": in_cls = False
                    elif c == "/" and not in_cls: break
                    elif c == "\n": raise ValueError(f"unterminated regex at {i}")
                    j += 1
                j += 1
                while j < n and (src[j].isalnum()): j += 1
                out.append(src[i:j]); i = j; prev = ")"; continue
        if ch == "{": depth += 1
        elif ch == "}": depth -= 1
        out.append(ch)
        if not ch.isspace():
            prev = "w" if (ch.isalnum() or ch in "_$") else (")" if ch in ")]" else ch)
        i += 1
    text = "".join(out)
    lines = [l for l in text.split("\n") if not (MARK in l and l.replace(MARK, "").strip() == "")]
    return "\n".join(l.replace(MARK, "").rstrip() if MARK in l else l for l in lines)


def strip_html(src: str, keep=("FIG",)) -> str:
    """HTML comments (except placeholders like <!--FIG-->) and comments inside <script type="module"> blocks."""
    keep_re = "|".join(re.escape(k) for k in keep)
    src = re.sub(rf"<!--(?!(?:{keep_re})-->).*?-->\n?", "", src, flags=re.S)
    return re.sub(r'(<script type="module">)(.*?)(</script>)', lambda m: m.group(1) + strip_js(m.group(2)) + m.group(3),
                  src, flags=re.S)


def strip_css(src: str) -> str:
    return re.sub(r"/\*.*?\*/\n?", "", src, flags=re.S)
