"""The project page: every link, id and file it names is there, and every style value comes from the tokens."""
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGES = [ROOT / "index.html", *sorted((ROOT / "pages").glob("*.html"))]
SHEETS = sorted((ROOT / "pages" / "assets").glob("*.css"))
CODE = "https://github.com/Andqiu1/3DSliceAI/"
VOID = set("area base br col embed hr img input link meta source track wbr path rect circle line polyline polygon ellipse use stop".split())
# These two make the ids of their slides themselves: a link to "#3" is slide 3.
DECKS = {"presentation.html", "slides.html"}
name = lambda p: p.relative_to(ROOT).as_posix()


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids, self.links, self.faults, self.open = [], [], [], []
        self.text = path.read_text(encoding="utf-8")
        self.feed(self.text)
        self.faults += [f"<{t}> is never closed" for t in self.open]

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        self.links += [attrs[k] for k in ("href", "src") if attrs.get(k)]
        if tag == "img" and "alt" not in attrs:
            self.faults.append(f"no alt text: {attrs.get('src')}")
        if tag not in VOID:
            self.open.append(tag)

    def handle_startendtag(self, tag, attrs):
        if "id" in dict(attrs):
            self.ids.append(dict(attrs)["id"])

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if not self.open or self.open[-1] != tag:
            self.faults.append(f"</{tag}> closes nothing in line {self.getpos()[0]}")
        while tag in self.open and self.open.pop() != tag:
            pass


READ = {p: Page(p) for p in PAGES}


@pytest.mark.parametrize("path", PAGES, ids=name)
def test_page_is_well_formed(path):
    page = READ[path]
    assert not page.faults
    assert len(set(page.ids)) == len(page.ids), sorted({i for i in page.ids if page.ids.count(i) > 1})
    assert "\u2014" not in page.text, "the site uses no em dashes"


@pytest.mark.parametrize("path", PAGES, ids=name)
def test_links_lead_somewhere(path):
    missing = []
    for link in READ[path].links:
        if link.startswith((CODE + "blob/main/", CODE + "tree/main/")):
            target = ROOT / link[len(CODE):].split("/", 2)[2].split("#")[0].replace("%20", " ")
            if not target.exists():
                missing.append(link)
            continue
        if re.match(r"(https?|data|mailto):", link):
            continue
        file, _, mark = link.partition("#")
        target = (path.parent / file.split("?")[0]).resolve() if file else path
        if target.is_dir():
            target /= "index.html"
        if not target.is_file():
            missing.append(link)
        elif mark and target in READ and target.name not in DECKS and mark not in READ[target].ids:
            missing.append(link + " (no such place on that page)")
    assert not missing


def test_one_version_of_each_file():
    """A style sheet or script that changes gets a new ?v=, in every page that loads it: otherwise browsers mix old and new."""
    seen = {}
    for path, page in READ.items():
        for link in page.links:
            if re.search(r"\.(css|js)(\?|$)", link) and not re.match(r"https?:", link):
                file, _, version = link.partition("?")
                seen.setdefault((path.parent / file).resolve().name, {}).setdefault(version, []).append(name(path))
    assert not {f: v for f, v in seen.items() if len(v) > 1 or "" in v}


def test_old_address_forwards():
    text = READ[ROOT / "pages" / "index.html"].text
    assert 'location.replace("../" + location.search + location.hash)' in text and 'url=../"' in text


TOKENS = set(re.findall(r"(--[\w-]+)\s*:", (ROOT / "pages/assets/tokens.css").read_text(encoding="utf-8")))
OWN = set().union(*(re.findall(r"(--[\w-]+)\s*:", p.read_text(encoding="utf-8")) for p in [*SHEETS, *PAGES]))


@pytest.mark.parametrize("path", [*SHEETS, *PAGES], ids=name)
def test_styles_use_tokens(path):
    text = path.read_text(encoding="utf-8")
    assert not set(re.findall(r"var\((--[\w-]+)", text)) - TOKENS - OWN, "a token that nobody defines"
    if path.suffix == ".css":
        rules = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        assert rules.count("{") == rules.count("}")
        if path.name != "tokens.css":
            assert not re.findall(r":[^;{}]*(#[0-9a-fA-F]{3,8}\b|rgba?\([^)]*\))", rules), "a color outside tokens.css"
