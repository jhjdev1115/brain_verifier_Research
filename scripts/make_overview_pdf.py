import sys
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

OUT = sys.argv[1]
NG = "/System/Library/AssetsV2/com_apple_MobileAsset_Font8/7a0b5c0f3c1d41c4c52a33343496c9c65ad52c50.asset/AssetData/NanumGothic.ttc"
names = {}
for i in range(3):
    f = TTFont(f"NG{i}", NG, subfontIndex=i)
    pdfmetrics.registerFont(f)
    names[f.face.name.decode() if isinstance(f.face.name, bytes) else str(f.face.name)] = f"NG{i}"
print(names)
R = next(v for k, v in names.items() if k.endswith("NanumGothic"))
B = next(v for k, v in names.items() if k.endswith("Bold") and "Extra" not in k)

W, H = 842, 595
INK, SUB, MUTE = HexColor("#2C2C2A"), HexColor("#5F5E5A"), HexColor("#888780")
GRAY_F, GRAY_S = HexColor("#F1EFE8"), HexColor("#888780")
TEAL_F, TEAL_S, TEAL_T, TEAL_T2 = HexColor("#E1F5EE"), HexColor("#0F6E56"), HexColor("#085041"), HexColor("#0F6E56")
AMB_F, AMB_S, AMB_T = HexColor("#FAEEDA"), HexColor("#BA7517"), HexColor("#633806")
WHITE, LINE = HexColor("#FFFFFF"), HexColor("#B4B2A9")

c = canvas.Canvas(OUT, pagesize=(W, H))
c.setTitle("질감 검증기 연구 개요")
warn = []

def fit(s, font, size, maxw):
    while pdfmetrics.stringWidth(s, font, size) > maxw and size > 7:
        size -= 0.5
    return size

def text(x, y, s, font=R, size=12, color=INK, anchor="l", maxw=None):
    if maxw:
        ns = fit(s, font, size, maxw)
        if ns < size - 1.5: warn.append((s, size, ns))
        size = ns
    c.setFont(font, size); c.setFillColor(color)
    yy = H - y - size * 0.36
    if anchor == "c": c.drawCentredString(x, yy, s)
    elif anchor == "r": c.drawRightString(x, yy, s)
    else: c.drawString(x, yy, s)

def box(x, y, w, h, fill=WHITE, stroke=LINE, r=8, lw=0.8, dash=None):
    c.setFillColor(fill); c.setStrokeColor(stroke); c.setLineWidth(lw)
    c.setDash(dash or [])
    c.roundRect(x, H - y - h, w, h, r, stroke=1, fill=1)
    c.setDash([])

def node(x, y, w, h, title, sub=None, fill=WHITE, stroke=LINE, tcol=INK, scol=SUB, ts=13, ss=10.5):
    box(x, y, w, h, fill, stroke)
    if sub:
        text(x + w / 2, y + h / 2 - 9, title, B, ts, tcol, "c", w - 14)
        text(x + w / 2, y + h / 2 + 10, sub, R, ss, scol, "c", w - 12)
    else:
        text(x + w / 2, y + h / 2, title, B, ts, tcol, "c", w - 14)

def arrow(pts, color=SUB, lw=1.2, dash=None):
    c.setStrokeColor(color); c.setFillColor(color); c.setLineWidth(lw); c.setDash(dash or [])
    p = c.beginPath(); p.moveTo(pts[0][0], H - pts[0][1])
    for x, y in pts[1:]: p.lineTo(x, H - y)
    c.setLineJoin(1); c.drawPath(p, stroke=1, fill=0); c.setDash([])
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    import math
    a = math.atan2(-(y2 - y1), x2 - x1); L, wd = 7, 3.6
    bx, by = x2 - L * math.cos(a), (H - y2) - L * math.sin(a)
    q = c.beginPath(); q.moveTo(x2, H - y2)
    q.lineTo(bx + wd * math.sin(a), by - wd * math.cos(a)); q.lineTo(bx - wd * math.sin(a), by + wd * math.cos(a)); q.close()
    c.drawPath(q, stroke=0, fill=1)

def footer(n):
    text(W - 56, H - 30, f"{n} / 3", R, 9.5, MUTE, "r")

# ---------- page 1
text(W / 2, 258, "연구 주제", B, 14, TEAL_S, "c")
c.setStrokeColor(TEAL_S); c.setLineWidth(1.2); c.line(W / 2 - 22, H - 276, W / 2 + 22, H - 276)
text(W / 2, 318, "AI 영상의 질감을 생성 도중에 검사하고 고치는 검증기 모듈 만들기", B, 25, INK, "c", W - 120)
text(W / 2, H - 60, "2026년 12월 9일 · 계획 단계", R, 10.5, MUTE, "c")
footer(1); c.showPage()

# ---------- page 2
text(56, 62, "현재: Wan 2.1이 영상을 만드는 과정", B, 22)
text(56, 90, "설명문 하나가 영상이 되기까지", R, 12.5, SUB)
node(56, 176, 112, 60, "프롬프트", "만들 영상의 설명문")
node(196, 176, 136, 60, "글 인코더 (T5)", "글을 숫자로 바꿈")
node(56, 316, 112, 60, "무작위 노이즈", "압축된 크기의 잡음")
box(372, 140, 244, 280, GRAY_F, GRAY_S, r=14)
text(494, 162, "생성 모델 (DiT)", B, 14, INK, "c")
text(494, 181, "블록 30개 × 50단계", R, 11, SUB, "c")
labels = ["블록 1–5", "블록 6–10", "블록 11–15", "블록 16–20", "블록 21–25", "블록 26–30"]
for i, lb in enumerate(labels):
    y = 200 + 29 * i
    box(396, y, 170, 22, WHITE, LINE, r=5, lw=0.7)
    text(481, y + 11, lb, R, 10.5, INK, "c")
arrow([(566, 356), (590, 356), (590, 211), (569, 211)], SUB, 1.0)
text(494, 396, "노이즈를 조금씩 걷어내며 50번 반복", R, 10.5, SUB, "c", 224)
node(656, 176, 130, 60, "압축기 디코더 (VAE)", "압축을 풀어 영상으로", ts=12.5)
node(656, 316, 130, 60, "완성 영상", "480×832, 33프레임")
arrow([(168, 206), (194, 206)]); arrow([(332, 206), (370, 206)])
arrow([(168, 346), (370, 346)]); arrow([(616, 206), (654, 206)]); arrow([(721, 236), (721, 314)])
for cx, y, lab in [(494, 110, "뭉개짐 후보 1"), (721, 146, "뭉개짐 후보 2")]:
    box(cx - 52, y, 104, 22, AMB_F, AMB_S, r=11, lw=0.8)
    text(cx, y + 11, lab, B, 10.5, AMB_T, "c")
text(56, 470, "질감이 뭉개질 수 있는 곳은 두 군데다: 생성 모델, 그리고 압축기.", R, 13.5, INK)
text(56, 494, "어느 쪽이 원인인지는 1월 진단 실험으로 확인한다.", R, 13.5, INK)
text(56, H - 30, "Wan 2.1 T2V 1.3B 기준. 해상도와 프레임 수는 우리 실험 설정.", R, 9.5, MUTE)
footer(2); c.showPage()

# ---------- page 3
text(56, 62, "계획: 검증기 모듈을 붙인 구조", B, 22)
text(56, 90, "Wan은 그대로 두고, 바깥에서 붙인다", R, 12.5, SUB)
node(56, 215, 124, 60, "프롬프트와 노이즈", "2쪽과 같음", ts=12.5)
box(216, 120, 260, 262, GRAY_F, GRAY_S, r=14)
text(346, 142, "생성 모델 (DiT)", B, 14, INK, "c")
text(346, 161, "가중치 그대로", R, 11, SUB, "c")
for i, lb in enumerate(labels):
    y = 176 + 23 * i
    if i == 4:
        box(240, y, 212, 18, TEAL_F, TEAL_S, r=5, lw=1.0)
        text(346, y + 9, "질감 블록 (위치는 실험으로 찾음)", B, 10, TEAL_T, "c", 200)
    else:
        box(240, y, 212, 18, WHITE, LINE, r=5, lw=0.7)
        text(346, y + 9, lb, R, 10, INK, "c")
box(240, 330, 212, 34, WHITE, LINE, r=6)
text(346, 347, "중간 결과 (매 단계 꺼내 봄)", B, 11.5, INK, "c", 200)
arrow([(346, 309), (346, 328)], SUB, 1.0)
arrow([(180, 245), (214, 245)])
box(516, 120, 270, 262, TEAL_F, TEAL_S, r=14)
text(651, 142, "우리 모듈", B, 14, TEAL_T, "c")
text(651, 161, "붙였다 뗄 수 있음", R, 11, TEAL_T2, "c")
node(536, 178, 230, 62, "조절기", "점수가 기준보다 낮으면 세기를 올림")
box(536, 276, 230, 92, WHITE, LINE)
text(651, 294, "검증기: 질감 점수 계산", B, 13, INK, "c")
text(651, 319, "0번: 고주파 에너지 측정 (완성)", R, 10.5, SUB, "c", 216)
text(651, 339, "1번: 실제·생성 짝으로 학습한 모델 (예정)", R, 10.5, SUB, "c", 216)
arrow([(452, 355), (534, 355)], TEAL_S, 1.4)
arrow([(651, 276), (651, 242)], TEAL_S, 1.4)
arrow([(536, 209), (496, 209), (496, 277), (454, 277)], TEAL_S, 1.4)
node(216, 414, 130, 50, "압축기 디코더 (VAE)", ts=12)
node(382, 414, 94, 50, "완성 영상", ts=12.5)
arrow([(281, 382), (281, 412)]); arrow([(346, 439), (380, 439)])
box(516, 414, 270, 50, WHITE, TEAL_S, r=8, lw=0.8, dash=[4, 3])
text(651, 430, "검증기 학습 자료", B, 12, TEAL_T, "c")
text(651, 449, "실제 영상(압축기 통과)과 Wan 생성 영상의 짝", R, 10.5, SUB, "c", 256)
arrow([(651, 414), (651, 384)], TEAL_S, 1.0, dash=[4, 3])
box(56, 496, 14, 14, TEAL_F, TEAL_S, r=3); text(78, 503, "우리가 만드는 부분", R, 11, SUB)
box(196, 496, 14, 14, GRAY_F, GRAY_S, r=3); text(218, 503, "Wan (고치지 않음)", R, 11, SUB)
text(56, 530, "검증기 점수로 질감 블록의 세기만 바꾼다. 다시 생성하지 않고, Wan을 다시 학습시키지도 않는다.", R, 13, INK, "l", W - 112)
text(56, 552, "아직 계획 단계이고 실험 결과는 없다.", R, 13, INK)
footer(3); c.showPage()
c.save()
print("shrunk:", warn)
