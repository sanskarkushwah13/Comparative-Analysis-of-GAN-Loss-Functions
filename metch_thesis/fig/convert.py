from pathlib import Path
from svglib.svglib import svg2rlg
from reportlab.graphics import renderPDF

svg_files = list(Path(".").glob("*.svg"))

for svg in svg_files:

    pdf = svg.with_suffix(".pdf")

    try:
        drawing = svg2rlg(str(svg))
        renderPDF.drawToFile(drawing, str(pdf))

        print(f"✓ {svg.name} -> {pdf.name}")

    except Exception as e:
        print(f"✗ Error: {svg.name}")
        print(e)

print("\nDone!")