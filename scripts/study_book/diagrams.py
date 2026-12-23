"""Hand-laid SVG diagrams for the study book. Blue = high level, green = low level, orange = error."""
BLUE, AQUA, ORANGE, INK, SUB, LINE = "#1b64be", "#00896e", "#d9560f", "#1f2328", "#5d636b", "#9aa1a9"
FILL = {BLUE: "#eaf2fd", AQUA: "#e3f6f1", ORANGE: "#fdeee5", LINE: "#f4f5f7"}


class D:
    def __init__(self, w, h):
        self.w, self.h, self.o = w, h, []

    def box(self, x, y, w, h, title, sub=(), c=LINE, size=13):
        self.o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{FILL[c]}" stroke="{c}" stroke-width="1.2"/>')
        sub = [sub] if isinstance(sub, str) else list(sub)
        top = y + h / 2 - (len(sub) * 16) / 2 + size * 0.36
        self.text(x + w / 2, top, title, size, INK, 700)
        for i, s in enumerate(sub): self.text(x + w / 2, top + 17 + i * 15.5, s, 11, SUB)
        return self

    def text(self, x, y, s, size=11.5, c=SUB, weight=400, anchor="middle"):
        self.o.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>')
        return self

    def arrow(self, pts, c=LINE, dash=False, w=1.6):
        d = "M" + " L".join(f"{x} {y}" for x, y in pts)
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        n = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5; ux, uy = (x1 - x0) / n, (y1 - y0) / n
        bx, by = x1 - ux * 8, y1 - uy * 8
        self.o.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linejoin="round"{" stroke-dasharray=\'5 4\'" if dash else ""}/>')
        self.o.append(f'<path d="M{x1} {y1} L{bx - uy * 4.3} {by + ux * 4.3} L{bx + uy * 4.3} {by - ux * 4.3} Z" fill="{c}"/>')
        return self

    def circle(self, x, y, r, s, c=ORANGE, size=15):
        self.o.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{FILL[c]}" stroke="{c}" stroke-width="1.4"/>')
        return self.text(x, y + size * 0.35, s, size, INK, 700)

    def svg(self):
        return f'<svg viewBox="0 0 {self.w} {self.h}" xmlns="http://www.w3.org/2000/svg">{"".join(self.o)}</svg>'


def knowledge_map():
    d = D(560, 262)
    for x, t, s in ((0, "신경망", ("1~3장", "어떻게 배우고", "이미지를 어떻게 다루나")), (192, "그림 만들기", ("4~6장", "노이즈에서 어떻게", "그림이 나오나")), (384, "뇌와 질감", ("7~9장", "질감이란 무엇이고", "뇌는 어떻게 예측하나"))):
        d.box(x, 2, 176, 92, t, s, size=14)
    for x in (88, 280, 472): d.arrow([(x, 95), (x, 112), (280, 112), (280, 130)] if x != 280 else [(280, 95), (280, 130)])
    d.box(152, 132, 256, 50, "예측 피드백 부품 설계", "10장", BLUE, 14)
    d.arrow([(280, 183), (280, 206)])
    d.box(152, 208, 256, 50, "공정한 실험과 시작 준비", "11~14장", BLUE, 14)
    return d.svg()


def learning_loop():
    d = D(560, 150)
    d.box(0, 34, 84, 48, "입력").box(132, 24, 140, 68, "신경망", "파라미터 수천~수십억 개", BLUE).box(320, 34, 84, 48, "출력").box(452, 24, 108, 68, "손실", "정답과 비교", ORANGE)
    d.arrow([(85, 58), (130, 58)]).arrow([(273, 58), (318, 58)]).arrow([(405, 58), (450, 58)])
    d.arrow([(506, 93), (506, 122), (202, 122), (202, 94)], ORANGE)
    d.text(354, 142, "역전파로 각 파라미터의 책임을 구하고, 그만큼 조금 고친다", 11.5)
    return d.svg()


def _unet(d, fb=False):
    d.box(52, 14, 118, 46, "low1", "64×64 · 특징 48개", AQUA).box(92, 92, 118, 46, "low2", "32×32 · 특징 96개", AQUA)
    d.box(214, 176, 132, 46, "high", "16×16 · 특징 144개", BLUE)
    d.box(350, 92, 118, 46, "dec2", "32×32", LINE).box(390, 14, 118, 46, "dec1", "64×64", LINE)
    d.arrow([(111, 61), (111, 76), (151, 76), (151, 91)]).arrow([(151, 139), (151, 199), (212, 199)])
    d.arrow([(347, 199), (409, 199), (409, 140)]).arrow([(449, 91), (449, 62)])
    d.arrow([(14, 37), (50, 37)]).arrow([(509, 37), (546, 37)])
    d.text(26, 26, "입력").text(534, 26, "출력")


def unet():
    d = D(560, 228); _unet(d)
    d.arrow([(171, 37), (388, 37)], AQUA).arrow([(211, 115), (348, 115)], AQUA)
    d.text(280, 29, "skip connection", 11.5).text(280, 107, "skip connection", 11.5)
    d.text(90, 182, "줄이면서", 11).text(90, 197, "큰 구조 파악", 11).text(478, 182, "키우면서", 11).text(478, 197, "무늬 되살리기", 11)
    return d.svg()


def unet_feedback():
    d = D(560, 246); _unet(d)
    for y, xa, xb, px, py in ((37, 171, 388, 449, 91), (115, 211, 348, 280, 175)):
        d.arrow([(xa, y), (264, y)], AQUA).circle(280, y, 14, "−").arrow([(295, y), (xb, y)], ORANGE)
    d.arrow([(280, 175), (280, 131)], BLUE)
    d.arrow([(372, 91), (372, 72), (280, 72), (280, 53)], BLUE)
    d.text(288, 157, "예측", 11.5, BLUE, 700, "start").text(318, 66, "예측", 11.5, BLUE, 700)
    d.text(336, 29, "오차로 보정", 11.5, ORANGE, 700).text(320, 107, "보정", 11.5, ORANGE, 700)
    d.text(280, 242, "파란 선은 위에서 내려오는 예측, 주황 선은 예측이 빗나간 만큼의 보정이다", 11.5)
    return d.svg()


def latent():
    d = D(560, 118)
    d.box(0, 18, 74, 74, "이미지", "512×512").box(104, 30, 84, 50, "인코더", "VAE", AQUA).box(218, 30, 124, 50, "확산 모델", "64×64에서 생성", BLUE)
    d.box(372, 30, 84, 50, "디코더", "VAE", AQUA).box(486, 18, 74, 74, "이미지", "512×512")
    for a, b in ((75, 102), (189, 216), (343, 370), (457, 484)): d.arrow([(a, 55), (b, 55)])
    d.text(280, 110, "새 그림을 만들 때는 인코더를 쓰지 않고, 가운데에서 노이즈로 시작한다", 11.5)
    return d.svg()


def visual_path():
    d = D(560, 150)
    for i, (t, s, c) in enumerate((("V1", ("선의 방향", "촘촘함"), AQUA), ("V2", ("질감의 통계",), AQUA), ("V4", ("모양의 조각",), BLUE), ("IT", ("물체",), BLUE))):
        x = 62 + i * 130; d.box(x, 34, 94, 62, t, s, c, 15)
        if i: d.arrow([(x - 35, 54), (x - 2, 54)]).arrow([(x - 2, 78), (x - 35, 78)], ORANGE, True)
    d.arrow([(14, 65), (60, 65)]).text(30, 54, "눈")
    d.text(280, 18, "앞으로 가는 신호: 단순한 특징에서 복잡한 특징으로", 11.5).text(280, 122, "되돌아오는 신호(되먹임): 위에서 아래로도 연결되어 있다", 11.5, ORANGE, 700)
    return d.svg()


def pc_loop():
    d = D(560, 196)
    d.box(190, 4, 180, 48, "상위 표현 r", "“이건 천이다”", BLUE, 14).box(190, 144, 180, 48, "하위 입력 x", "눈에 들어온 무늬", AQUA, 14)
    d.circle(280, 98, 17, "−")
    d.arrow([(222, 53), (222, 98), (261, 98)], BLUE).arrow([(280, 143), (280, 117)], AQUA).arrow([(298, 98), (338, 98), (338, 54)], ORANGE)
    d.text(212, 82, "예측 Ur", 12.5, BLUE, 700, "end").text(212, 99, "“천이면 이런 무늬겠지”", 11, SUB, 400, "end")
    d.text(350, 82, "오차 x − Ur", 12.5, ORANGE, 700, "start").text(350, 99, "맞지 않은 부분만 올린다", 11, SUB, 400, "start")
    return d.svg()


def ablation():
    d = D(560, 170)
    for x, t, s, c in ((0, "A", ("기준선", "재질 조건만"), LINE), (148, "B", ("A + 계층", "피드백 없음"), AQUA), (296, "C", ("B + 피드백", "핵심 가설"), BLUE), (444, "D", ("C에서 피드백에만", "틀린 재질을 준다"), ORANGE)):
        d.box(x, 10, 116, 74, t, s, c, 16)
    for x in (117, 265, 413): d.arrow([(x, 47), (x + 29, 47)])
    for x, a, b in ((132, "계층만으로", "좋아지나?"), (280, "피드백이", "더 좋게 하나?"), (428, "재질 정보를", "정말 쓰나?")):
        d.arrow([(x, 104), (x, 60)], LINE, True, 1.1).text(x, 122, a, 12, INK, 700).text(x, 139, b, 12, INK, 700)
    d.text(280, 164, "칸 하나를 옮길 때마다 딱 한 가지만 바뀐다", 11.5)
    return d.svg()


ALL = {f.__name__: f for f in (knowledge_map, learning_loop, unet, unet_feedback, latent, visual_path, pc_loop, ablation)}
