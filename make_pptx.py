from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


# ── Colour palette ─────────────────────────────────────────────────────────
DARK_BG    = RGBColor(0x0D, 0x1B, 0x2A)   # deep navy
ACCENT     = RGBColor(0x00, 0xC2, 0xFF)   # electric blue
WHITE      = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_GREY = RGBColor(0xCC, 0xD6, 0xE0)
GREEN      = RGBColor(0x00, 0xE5, 0x96)


def set_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_textbox(slide, text, left, top, width, height,
                font_size=18, bold=False, color=WHITE,
                align=PP_ALIGN.LEFT, italic=False):
    txBox = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return txBox


def add_bullet_box(slide, title, bullets, left, top, width, height,
                   title_size=16, bullet_size=13):
    txBox = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True

    # title line
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    run = p.add_run()
    run.text = title
    run.font.size = Pt(title_size)
    run.font.bold = True
    run.font.color.rgb = ACCENT

    for b in bullets:
        p = tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_before = Pt(4)
        run = p.add_run()
        run.text = f"  • {b}"
        run.font.size = Pt(bullet_size)
        run.font.color.rgb = LIGHT_GREY


def divider(slide, top, color=ACCENT):
    left   = Inches(0.5)
    width  = Inches(9.0)
    height = Inches(0.04)
    shape  = slide.shapes.add_shape(
        1,  # MSO_SHAPE_TYPE.RECTANGLE
        left, Inches(top), width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()


prs = Presentation()
prs.slide_width  = Inches(10)
prs.slide_height = Inches(5.625)
blank = prs.slide_layouts[6]   # completely blank layout


# ══════════════════════════════════════════════════════════════════════════════
# Slide 1 — Title
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(blank)
set_bg(s, DARK_BG)

add_textbox(s, "NSL Bridge", 0.5, 0.6, 9, 1.2,
            font_size=52, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)
add_textbox(s, "Real-Time Nepali Sign Language Translation",
            0.5, 1.9, 9, 0.6, font_size=20, color=WHITE, align=PP_ALIGN.CENTER)
divider(s, 2.7)
add_textbox(s, "Breaking communication barriers for the Deaf & Hard-of-Hearing community in Nepal",
            0.5, 2.85, 9, 0.8, font_size=14, italic=True,
            color=LIGHT_GREY, align=PP_ALIGN.CENTER)
add_textbox(s, "B2B · Social Enterprise · AI/ML",
            0.5, 4.0, 9, 0.5, font_size=13, color=GREEN, align=PP_ALIGN.CENTER)


# ══════════════════════════════════════════════════════════════════════════════
# Slide 2 — Problem
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(blank)
set_bg(s, DARK_BG)

add_textbox(s, "The Problem", 0.5, 0.35, 9, 0.7,
            font_size=32, bold=True, color=ACCENT)
divider(s, 1.15)

stats = [
    ("~1 Million",  "Deaf & Hard-of-Hearing people in Nepal"),
    ("< 500",       "Certified sign language interpreters nationally"),
    ("0",           "Real-time NSL translation tools publicly available"),
    ("High barrier","Access to education, healthcare & employment"),
]
x_positions = [0.4, 2.9, 5.4, 7.9]
for i, (num, desc) in enumerate(stats):
    x = x_positions[i]
    add_textbox(s, num,  x, 1.5, 2.2, 0.7, font_size=22, bold=True, color=GREEN)
    add_textbox(s, desc, x, 2.2, 2.2, 1.0, font_size=11, color=LIGHT_GREY)

add_textbox(s,
    "No standardised NSL dataset exists. Prior research covers only individual letters — "
    "word-level & sentence-level recognition remains unsolved.",
    0.5, 3.6, 9, 0.9, font_size=13, italic=True, color=LIGHT_GREY)


# ══════════════════════════════════════════════════════════════════════════════
# Slide 3 — Solution
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(blank)
set_bg(s, DARK_BG)

add_textbox(s, "Our Solution", 0.5, 0.35, 9, 0.7,
            font_size=32, bold=True, color=ACCENT)
divider(s, 1.15)

add_textbox(s,
    "NSL Bridge is an AI-powered, real-time Nepali Sign Language translation platform "
    "that converts hand gestures into text (and speech) — no specialist interpreter required.",
    0.5, 1.3, 9, 1.0, font_size=14, color=WHITE)

add_bullet_box(s, "How It Works", [
    "Webcam captures hand movements in real time",
    "MediaPipe extracts 21 3D landmarks per hand (both hands tracked simultaneously)",
    "LSTM neural network / DTW pattern matching recognises gesture sequences",
    "Predicted sign displayed as text overlay instantly",
    "Modular pipeline — plug in new signs without retraining from scratch",
], 0.5, 2.4, 9, 2.8, title_size=15, bullet_size=12)


# ══════════════════════════════════════════════════════════════════════════════
# Slide 4 — Technology
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(blank)
set_bg(s, DARK_BG)

add_textbox(s, "Technology Stack", 0.5, 0.35, 9, 0.7,
            font_size=32, bold=True, color=ACCENT)
divider(s, 1.15)

add_bullet_box(s, "Computer Vision", [
    "MediaPipe Hands — real-time 2-hand landmark detection",
    "OpenCV — video capture & frame processing",
], 0.5, 1.4, 4.5, 2.0)

add_bullet_box(s, "Machine Learning", [
    "PyTorch LSTM — temporal gesture sequence classification",
    "DTW (Dynamic Time Warping) — reference matching, zero training needed",
    "Random Forest baseline for static signs",
], 5.0, 1.4, 4.5, 2.0)

add_bullet_box(s, "Data", [
    "795+ NSL word videos sourced from deafnepal.org.np",
    "NSL Alphabet dataset — 22 signers × 36 consonants + vowels",
    "Custom webcam recording tool for personal reference sets",
], 0.5, 3.3, 4.5, 2.0)

add_bullet_box(s, "Infrastructure", [
    "Python — fully open source stack",
    "Runs on CPU — no GPU required for deployment",
    "REST-ready for web/mobile integration",
], 5.0, 3.3, 4.5, 2.0)


# ══════════════════════════════════════════════════════════════════════════════
# Slide 5 — Market & Business Model
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(blank)
set_bg(s, DARK_BG)

add_textbox(s, "Business Model  —  B2B / Social Enterprise",
            0.5, 0.35, 9, 0.7, font_size=28, bold=True, color=ACCENT)
divider(s, 1.15)

add_bullet_box(s, "Primary Customers (B2B)", [
    "Hospitals & clinics — communicate with Deaf patients without interpreters",
    "Government agencies — accessible public services (courts, police, civil offices)",
    "Schools & universities — inclusive education for Deaf students",
    "Banks & financial institutions — accessible customer service",
], 0.5, 1.35, 4.6, 2.5)

add_bullet_box(s, "Monetisation Streams", [
    "SaaS API licensing — per-call or monthly subscription for enterprises",
    "White-label SDK — embedded into hospital/school software systems",
    "Government tenders — accessible public service contracts",
    "NGO & INGO grants — disability inclusion & digital equity funding",
    "Consumer app (B2C) — freemium mobile app for families & caregivers",
    "Training data licensing — sell curated NSL dataset to researchers",
], 5.1, 1.35, 4.6, 2.5)

add_textbox(s,
    "Social Enterprise model: commercial B2B revenue cross-subsidises free/low-cost access "
    "for individuals, NGOs and rural communities.",
    0.5, 4.55, 9, 0.7, font_size=12, italic=True, color=GREEN)


# ══════════════════════════════════════════════════════════════════════════════
# Slide 6 — Impact & Traction
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(blank)
set_bg(s, DARK_BG)

add_textbox(s, "Impact & Traction", 0.5, 0.35, 9, 0.7,
            font_size=32, bold=True, color=ACCENT)
divider(s, 1.15)

add_bullet_box(s, "Social Impact", [
    "Removes dependence on scarce human interpreters",
    "Enables Deaf individuals to access healthcare, legal & financial services independently",
    "Supports inclusive education — teachers can understand Deaf students in real time",
    "Aligned with Nepal's disability rights legislation & UN SDG 10 (Reduced Inequalities)",
], 0.5, 1.35, 4.6, 2.8)

add_bullet_box(s, "Current Progress", [
    "Working prototype — live webcam translation running",
    "795+ word video dataset collected & processed",
    "22-signer alphabet dataset integrated for training",
    "LSTM + DTW dual-mode recognition pipeline built",
    "Press-to-sign UX — intuitive for non-technical users",
], 5.1, 1.35, 4.6, 2.8)

add_bullet_box(s, "Next Steps", [
    "Expand to 500+ word vocabulary",
    "Mobile app (Android) for field deployment",
    "Pilot with Kathmandu-based hospital",
    "Sentence-level recognition with transformer model",
], 0.5, 4.1, 9, 1.3, title_size=14, bullet_size=12)


# ══════════════════════════════════════════════════════════════════════════════
# Slide 7 — Team & Ask
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(blank)
set_bg(s, DARK_BG)

add_textbox(s, "The Ask", 0.5, 0.35, 9, 0.7,
            font_size=32, bold=True, color=ACCENT)
divider(s, 1.15)

add_textbox(s,
    "We are building the infrastructure for inclusive communication in Nepal.",
    0.5, 1.35, 9, 0.6, font_size=16, color=WHITE)

add_bullet_box(s, "What We Need", [
    "Mentorship — AI/ML expertise & product-market fit guidance",
    "Pilot partners — hospitals, schools or government agencies willing to trial",
    "Funding — to expand dataset, build mobile app & hire Deaf community advisors",
    "Network — connections to disability NGOs, INGO funders & healthcare providers",
], 0.5, 2.1, 9, 2.2)

add_textbox(s, "Let's make communication a right, not a privilege.",
            0.5, 4.5, 9, 0.7, font_size=18, bold=True,
            color=GREEN, align=PP_ALIGN.CENTER)


prs.save("NSL_Bridge_Pitch.pptx")
print("Saved: NSL_Bridge_Pitch.pptx")
