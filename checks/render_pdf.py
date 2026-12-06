"""Render every A4 page and make a contact sheet for print QA."""
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

output = Path(".cache/pdf-preview")
output.mkdir(parents=True, exist_ok=True)
for path in Path("output/pdf").glob("*.pdf"):
    with pymupdf.open(path) as document:
        sheet = Image.new("RGB", (960, 345 * ((len(document) + 3) // 4)), "#d9e2e8")
        for index, page in enumerate(document):
            assert abs(page.rect.width - 595.28) < .1 and abs(page.rect.height - 841.89) < .1
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(1.35, 1.35), alpha=False)
            pixmap.save(output / f"{path.stem}-{index+1:02d}.png")
            thumb = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
            thumb.thumbnail((225, 319))
            x, y = (index % 4) * 240 + 7, (index // 4) * 345
            sheet.paste(thumb, (x, y))
            ImageDraw.Draw(sheet).text((x + 5, y + 321), str(index + 1), fill="black")
            lines = [line for line in page.get_text().splitlines() if line.strip()]
            assert len(lines) >= 5, f"Nearly empty page {index+1}: {lines}"
            print(f"{path.stem}, {index+1}: {lines[:5]}")
        sheet.save(output / f"{path.stem}-preview.png")
