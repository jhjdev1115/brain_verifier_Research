"""Build the study book PDF: python build.py <out.pdf>
text/*.html + fig/*.svg + code pulled from the real source files -> HTML -> headless Chromium -> PDF."""
import ast, glob, html, io, keyword, re, subprocess, sys, tempfile, textwrap, tokenize
from pathlib import Path

import diagrams

HERE = Path(__file__).parent
OUT = Path(sys.argv[1]).resolve()
CHROME = sorted(glob.glob(str(Path.home() / "Library/Caches/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell")))[-1]
TITLE, SUB = "질감을 만드는 신경망", "뇌에서 배우는 질감 생성 연구, 시작하기 전에 알아야 할 것들"

# key: (authors, year, title, where, how far it was checked while making this book)
PART, ABST, BIB = "본문 일부 확인", "초록 확인", "서지 정보만 확인"
REFS = {
    "groupnorm": ("Wu, He", 2018, "Group Normalization", "arXiv:1803.08494", ABST),
    "resnet": ("He 외", 2015, "Deep Residual Learning for Image Recognition", "arXiv:1512.03385", ABST),
    "attention": ("Vaswani 외", 2017, "Attention Is All You Need", "arXiv:1706.03762", ABST),
    "film": ("Perez 외", 2017, "FiLM: Visual Reasoning with a General Conditioning Layer", "arXiv:1709.07871", ABST),
    "unet": ("Ronneberger 외", 2015, "U-Net: Convolutional Networks for Biomedical Image Segmentation", "arXiv:1505.04597", ABST),
    "layersync": ("Haghighi 외", 2025, "LayerSync: Self-aligning Intermediate Layers", "arXiv:2510.12581", ABST),
    "cogdpm": ("Chen 외", 2024, "CogDPM: Diffusion Probabilistic Models via Cognitive Predictive Coding", "arXiv:2405.02384", PART),
    "ddpm": ("Ho, Jain, Abbeel", 2020, "Denoising Diffusion Probabilistic Models", "arXiv:2006.11239", ABST),
    "ddim": ("Song, Meng, Ermon", 2020, "Denoising Diffusion Implicit Models", "arXiv:2010.02502", ABST),
    "cfg": ("Ho, Salimans", 2022, "Classifier-Free Diffusion Guidance", "arXiv:2207.12598", ABST),
    "vpred": ("Salimans, Ho", 2022, "Progressive Distillation for Fast Sampling of Diffusion Models", "arXiv:2202.00512", ABST),
    "wan": ("Team Wan", 2025, "Wan: Open and Advanced Large-Scale Video Generative Models", "arXiv:2503.20314", ABST),
    "ldm": ("Rombach 외", 2021, "High-Resolution Image Synthesis with Latent Diffusion Models", "arXiv:2112.10752", ABST),
    "vae": ("Kingma, Welling", 2013, "Auto-Encoding Variational Bayes", "arXiv:1312.6114", ABST),
    "dit": ("Peebles, Xie", 2022, "Scalable Diffusion Models with Transformers", "arXiv:2212.09748", ABST),
    "fleming": ("Fleming", 2014, "Visual perception of materials and their properties", "Vision Research 94:62–75", ABST),
    "ps": ("Portilla, Simoncelli", 2000, "A Parametric Texture Model Based on Joint Statistics of Complex Wavelet Coefficients", "Int. J. Computer Vision 40(1):49–70", BIB),
    "gatys": ("Gatys, Ecker, Bethge", 2015, "Texture Synthesis Using Convolutional Neural Networks", "arXiv:1505.07376", ABST),
    "ustyu": ("Ustyuzhaninov 외", 2016, "Texture Synthesis Using Shallow Convolutional Networks with Random Filters", "arXiv:1606.00021", ABST),
    "nst": ("Jing 외", 2017, "Neural Style Transfer: A Review", "arXiv:1705.04058", PART),
    "freeman": ("Freeman 외", 2013, "A functional and perceptual signature of the second visual area in primates", "Nature Neuroscience 16(7):974–981", PART),
    "ziemba": ("Ziemba 외", 2016, "Selectivity and tolerance for visual texture in macaque V2", "PNAS 113(22):E3140–E3149", PART),
    "rao": ("Rao, Ballard", 1999, "Predictive coding in the visual cortex", "Nature Neuroscience 2(1):79–87", ABST),
    "walsh": ("Walsh 외", 2020, "Evaluating the neurophysiological evidence for predictive processing as a model of perception", "Ann. N.Y. Acad. Sci. 1464:242–268", PART),
    "prednet": ("Lotter, Kreiman, Cox", 2016, "Deep Predictive Coding Networks for Video Prediction and Unsupervised Learning", "arXiv:1605.08104", ABST),
    "predify": ("Choksi 외", 2021, "Predify: Augmenting deep neural networks with brain-inspired predictive coding dynamics", "arXiv:2106.02749", ABST),
    "alamia": ("Alamia 외", 2021, "On the role of feedback in visual processing: a predictive coding perspective", "arXiv:2106.04225", ABST),
    "fid": ("Heusel 외", 2017, "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium", "arXiv:1706.08500", ABST),
    "kid": ("Bińkowski 외", 2018, "Demystifying MMD GANs", "arXiv:1801.01401", ABST),
    "gmmd": ("Napolitano, Nguyen", 2026, "Gram-MMD: A Texture-Aware Metric for Image Realism Assessment", "arXiv:2604.03064", ABST),
    "trig": ("Xu 외", 2026, "TRIG: Toward Measuring Texture Realism in Image Generation", "arXiv:2610.15164", PART),
    "dtd": ("Cimpoi 외", 2013, "Describing Textures in the Wild", "arXiv:1311.3618 · robots.ox.ac.uk/~vgg/data/dtd", ABST),
    "minc": ("Bell 외", 2014, "Material Recognition in the Wild with the Materials in Context Database", "arXiv:1412.0623 · opensurfaces.cs.cornell.edu", ABST),
    "matsynth": ("Vecchio, Deschaintre", 2024, "MatSynth: A Modern PBR Materials Dataset", "arXiv:2401.06056 · huggingface.co/datasets/gvecchio/MatSynth", ABST),
    "aidvar": ("Bi 외", 2026, "Adversarial Error Correction for Visual Autoregressive Generation", "arXiv:2605.24843", PART),
    "sftgan": ("Wang 외", 2018, "Recovering Realistic Texture in Image Super-resolution by Deep Spatial Feature Transform", "arXiv:1804.02815", ABST),
    "maxent": ("Zhao, Simoncelli", 2026, "Learning a Maximum Entropy Model for Visual Textures using Diffusion", "arXiv:2606.17342", PART),
    "gstn": ("DuTell 외", 2026, "GramStatTexNet: Efficient, Interpretable, and Neuro-Inspired Texture Analysis-by-Synthesis", "arXiv:2611.23755", PART),
    "luo": ("Luo", 2022, "Understanding Diffusion Models: A Unified Perspective", "arXiv:2208.11970", ABST),
}

i = lambda s: f"<mi>{s}</mi>"
o = lambda s: f'<mo stretchy="false">{s}</mo>' if s in "()‖" else f"<mo>{s}</mo>"
n = lambda s: f"<mn>{s}</mn>"
r = lambda *s: f"<mrow>{''.join(s)}</mrow>"
sub = lambda a, b: f"<msub>{a}{b}</msub>"
sup = lambda a, b: f"<msup>{a}{b}</msup>"
sq = lambda *s: f"<msqrt>{''.join(s)}</msqrt>"
fr = lambda a, b: f"<mfrac>{a}{b}</mfrac>"
hat = lambda s: f"<mover accent='true'>{i(s)}<mo>^</mo></mover>"
ab = sub("<mover accent='true'><mi>α</mi><mo>¯</mo></mover>", i("t"))
xt, x0, eth = sub(i("x"), i("t")), sub(i("x"), n(0)), sub(i("ε"), i("θ"))
norm2 = lambda *s: sup(r(o("‖"), *s, o("‖")), n(2))
EQ = {
    "update": r(i("w"), o("←"), i("w"), o("−"), i("η"), fr(r(o("∂"), i("L")), r(o("∂"), i("w")))),
    "film": r(sup(i("h"), o("′")), o("="), o("("), n(1), o("+"), i("γ"), o("("), i("c"), o(")"), o(")"), o("·"), i("h"), o("+"), i("β"), o("("), i("c"), o(")")),
    "forward": r(xt, o("="), sq(ab), x0, o("+"), sq(n(1), o("−"), ab), i("ε")),
    "loss": r(i("L"), o("="), norm2(i("ε"), o("−"), eth, o("("), xt, o(","), i("t"), o(","), i("m"), o(")"))),
    "x0": r(sub(hat("x"), n(0)), o("="), fr(r(xt, o("−"), sq(n(1), o("−"), ab), eth), sq(ab))),
    "cfg": r(hat("ε"), o("="), sub(i("ε"), "<mtext>조건 없음</mtext>"), o("+"), i("w"), o("("), sub(i("ε"), "<mtext>조건 있음</mtext>"), o("−"), sub(i("ε"), "<mtext>조건 없음</mtext>"), o(")")),
    "gram": r(sub(i("G"), r(i("i"), i("j"))), o("="), fr(n(1), r(i("H"), i("W"))), f"<munder>{o('∑')}{i('p')}</munder>", sub(i("F"), i("i")), o("("), i("p"), o(")"), sub(i("F"), i("j")), o("("), i("p"), o(")")),
    "pc": r(i("e"), o("="), i("x"), o("−"), i("U"), i("r"), "<mspace width='2.4em'/>", i("r"), o("←"), i("r"), o("+"), i("η"), o("("), sup(i("U"), "<mi mathvariant='normal'>T</mi>"), i("e"), o("−"), i("λ"), i("r"), o(")")),
    "total": r("<mtext>전체 손실</mtext>", o("="), norm2(i("ε"), o("−"), eth), o("+"), i("λ"), norm2("<mtext>하위 특징</mtext>", o("−"), "<mtext>예측</mtext>")),
    "fid": r("<mtext>FID</mtext>", o("="), norm2(sub(i("μ"), n(1)), o("−"), sub(i("μ"), n(2))), o("+"), "<mtext>Tr</mtext>", o("("), sub(i("Σ"), n(1)), o("+"), sub(i("Σ"), n(2)), o("−"), n(2), sup(r(o("("), sub(i("Σ"), n(1)), sub(i("Σ"), n(2)), o(")")), r(n(1), o("/"), n(2))), o(")")),
}


def highlight(src):
    out, pos, lines = [], (1, 0), src.splitlines(keepends=True)
    def between(a, b):
        if a[0] == b[0]: return lines[a[0] - 1][a[1]:b[1]]
        return lines[a[0] - 1][a[1]:] + "".join(lines[a[0]:b[0] - 1]) + (lines[b[0] - 1][:b[1]] if b[0] <= len(lines) else "")
    prev = ""
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        if t.type in (tokenize.INDENT, tokenize.DEDENT, tokenize.NEWLINE, tokenize.NL, tokenize.ENDMARKER): continue
        out.append(html.escape(between(pos, t.start)))
        cls = "c" if t.type == tokenize.COMMENT else "s" if t.type == tokenize.STRING else "k" if keyword.iskeyword(t.string) else "d" if prev in ("def", "class") else ""
        s = html.escape(t.string, quote=False)
        out.append(f"<i class={cls}>{s}</i>" if cls else s)
        pos, prev = t.end, t.string
    return "".join(out).rstrip()


def source(spec):
    """file.py:name[,name][:body] -> exactly the code in the repo, minus lines tagged #hide."""
    f, names, *opt = spec.split(":")
    text = (HERE / f).read_text(); lines = text.splitlines(); tree = ast.parse(text); blocks = []
    for name in names.split(","):
        scope = tree.body
        for part in name.split("."):
            node = next(x for x in scope if getattr(x, "name", None) == part); scope = node.body
        first = node
        if opt: first = node.body[1] if ast.get_docstring(node) else node.body[0]
        start = min([first.lineno] + [d.lineno for d in getattr(first, "decorator_list", [])])
        b = [re.sub(r"return .*#show:", "", l) for l in lines[start - 1:node.end_lineno] if not l.rstrip().endswith("#hide")]
        blocks.append(textwrap.dedent("\n".join(b)))
    return highlight("\n\n".join(blocks) + "\n")


cited, chapters = [], []


def cite(m):
    k = m[1]
    if k not in cited: cited.append(k)
    return f'<a class="cite" href="#ref-{k}">[{cited.index(k) + 1}]</a>'


def token(m):
    kind, _, arg = m[1].partition(":")
    if kind == "ch":
        num, title, lead = arg.split("|"); chapters.append((f"ch{num}", f"{num}장", title)); s = "" if len(chapters) == 1 else "</section>"
        return f'{s}<section class="pg-ch{num}" id="ch{num}"><h1><span class="no">{num}장&nbsp;</span>{title}</h1><p class="lead">{lead}</p>'
    if kind == "front":
        key, title = arg.split("|"); s = "" if not chapters else "</section>"; chapters.append((key, "", title))
        return f'{s}<section class="pg-{key}" id="{key}"><h1>{title}</h1>'
    if kind == "part":
        no, title, desc = arg.split("|"); chapters.append((f"part{no[0]}", no, title))
        return f'</section><section class="part" id="part{no[0]}"><div class="pno">{no}</div><div class="ptitle">{title}</div><p>{desc}</p>'
    if kind == "fig":
        name, cap = arg.split("|"); svg = re.sub(r"<\?xml.*?\?>|<!DOCTYPE.*?>|<metadata>.*?</metadata>", "", (HERE / f"fig/{name}.svg").read_text(), flags=re.S)
        svg = re.sub(r'(id="|url\(#|xlink:href="#)', lambda q: q[0] + name + "_", svg)
        return f"<figure>{svg}<figcaption>{cap}</figcaption></figure>"
    if kind == "svg":
        name, cap = arg.split("|"); return f'<figure class="dia">{diagrams.ALL[name]()}<figcaption>{cap}</figcaption></figure>'
    if kind == "code":
        spec, cap = arg.split("|"); return f'<div class="codebox"><div class="codecap">{cap}</div><pre class="code">{source(spec)}</pre></div>'
    if kind == "eq": return f'<div class="eq"><math display="block">{EQ[arg]}</math></div>'
    if kind == "m": return f"<math>{dict(x0=x0, xt=xt, abar=ab, eps=i("ε"), eth=eth)[arg]}</math>"
    if kind == "quiz": return '<div class="quiz"><div class="qh">확인 문제</div><ol>'
    if kind == "/quiz": return "</ol></div>"
    if kind == "refs":
        li = []
        for k in cited:
            a, y, t, w, c = REFS[k]
            li.append(f'<li id="ref-{k}">{a} ({y}). <i>{t}</i>. {w}. <span class="chk">{c}</span></li>')
        return f'<ol class="refs">{"".join(li)}</ol>'
    raise ValueError(m[0])


body = "\n".join(Path(p).read_text() for p in sorted(glob.glob(str(HERE / "text/*.html")), key=lambda p: (Path(p).name != "00_intro.html", Path(p).name)))
body = re.sub(r"\[\[(\w+)\]\]", cite, body)
body = re.sub(r"\{\{(/?\w+(?::.*?)?)\}\}", token, body, flags=re.S) + "</section>"
body = "".join(x if x.startswith(("<pre", "<svg", "<h1")) else re.sub(r"([)\]](?:</?\w+>)*)(?=[가-힣])", "\\1\u2060", x.replace("U-Net", '<span class="nb">U-Net</span>'))
               for x in re.split(r"(<pre.*?</pre>|<svg.*?</svg>|<h1>.*?</h1>)", body, flags=re.S))
assert set(cited) <= set(REFS), set(cited) - set(REFS)
print("unused refs:", set(REFS) - set(cited), "| em dashes:", body.count("—"))

HEAD = "".join(f'@page {k} {{ @top-left {{ content: "{(no + "  ") if no else ""}{t}"; }} }} .pg-{k} {{ page: {k}; }}\n' for k, no, t in chapters if not k.startswith("part"))


def toc(pages):
    rows = []
    for k, no, t in chapters:
        p = pages.get(k, "")
        if k.startswith("part"): rows.append(f'<div class="tpart"><a href="#{k}">{no} · {t}</a></div>')
        else: rows.append(f'<a class="trow{"" if no else " tfront"}" href="#{k}"><span class="tno">{no}</span><span>{t}</span><span class="dots"></span><span class="tp">{p}</span></a>')
    return "".join(rows)


def render(pages, out):
    doc = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>{TITLE}</title><style>{(HERE / "book.css").read_text()}{HEAD}</style></head><body>
<section class="cover"><div class="ct">{TITLE}</div><div class="cs">{SUB}</div><img src="file://{HERE}/fig/cover.png"><div class="cn">노이즈가 무늬가 되는 과정. 5장의 작은 확산 모델이 그린 것이다.</div></section>
<section class="toc"><div class="toch">차례</div>{toc(pages)}</section>{body}</body></html>"""
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "book.html"; f.write_text(doc)
        if len(sys.argv) > 2: Path(sys.argv[2]).write_text(doc)
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--allow-file-access-from-files", "--no-pdf-header-footer", "--generate-pdf-document-outline", f"--print-to-pdf={out}", f.as_uri()], check=True, capture_output=True)
    return [l.split("\t") for l in subprocess.run(["swift", str(HERE / "pdftool.swift"), "outline", str(out)], check=True, capture_output=True, text=True).stdout.splitlines()]


def pages_of(outline):
    found = {}
    for k, no, t in chapters:
        want = re.sub(r"\s", "", no + t)
        for row in outline:
            if len(row) == 3 and re.sub(r"\s", "", row[2]) == want: found[k] = row[1]; break
    return found


p1 = pages_of(render({}, OUT)); rows = render(p1, OUT); p2 = pages_of(rows)
assert p1 == p2 and all(k in p2 for k, _, _ in chapters if not k.startswith("part")), (p1, p2)
print(rows[-1], OUT)
