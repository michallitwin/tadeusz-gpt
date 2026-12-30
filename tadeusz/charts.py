"""Draw the charts of the README as SVG files, from the saved results.

uv run python -m tadeusz.charts
"""

import json
import statistics
from html import escape

from tadeusz.data import ROOT

FOLDER = ROOT / "docs" / "charts"
INK, SOFT, PAPER, LINE = "#1F2430", "#5D626D", "#FAF7F0", "#D9D2C3"
BURGUNDY, GRAY = "#8C2F39", "#8A8F98"  # our tuned model, and the baselines: docs/BRAND.md
FONT = "'Source Sans 3', 'Helvetica Neue', Arial, sans-serif"
BAR = 22


def text(x: float, y: float, content: str, size: int = 15, color: str = INK, bold: bool = False) -> str:
    """One line of text."""
    weight = 600 if bold else 400
    style = f'font-size="{size}" fill="{color}" font-weight="{weight}"'
    return f'<text x="{x}" y="{y}" {style}>{escape(content)}</text>'


def bar(x: float, y: float, width: float, color: str) -> str:
    """A horizontal bar that starts at zero, with a rounded end."""
    if width < 4:
        return f'<rect x="{x}" y="{y}" width="{max(width, 1)}" height="{BAR}" fill="{color}"/>'
    end, r = x + width, 4
    path = (
        f"M{x} {y}H{end - r}Q{end} {y} {end} {y + r}V{y + BAR - r}Q{end} {y + BAR} {end - r} {y + BAR}H{x}Z"
    )
    return f'<path d="{path}" fill="{color}"/>'


def panel(
    x: float, y: float, width: float, title: str, rows: list[tuple[str, float, str, str]], names: int
) -> list[str]:
    """Bars with a title. Each row is a name, a value, the label of the value and a color."""
    largest = max(value for _, value, _, _ in rows)
    start, room = x + names, width - names - 62  # the room at the end is for the label of the value
    parts = [text(x, y, title, color=SOFT)]
    bottom = y + 18 + len(rows) * 36
    for i, (name, value, label, color) in enumerate(rows):
        top = y + 18 + i * 36
        length = value / largest * room
        parts += [bar(start, top, length, color), text(start + length + 8, top + 16, label, bold=True)]
        if names:
            parts.append(text(x, top + 16, name))
    parts.append(f'<line x1="{start}" y1="{y + 12}" x2="{start}" y2="{bottom - 8}" stroke="{LINE}"/>')
    return parts


def save(name: str, height: int, title: str, description: str, parts: list[str]) -> None:
    """Write one chart, 760 wide."""
    body = "\n".join([text(24, 38, title, size=20, bold=True), *parts])
    FOLDER.mkdir(exist_ok=True)
    (FOLDER / f"{name}.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {height}" role="img" '
        f'aria-label="{escape(description)}" font-family="{FONT}">\n'
        f'<rect width="760" height="{height}" fill="{PAPER}"/>\n{body}\n</svg>\n',
        encoding="utf-8",
    )


def draw_lora(result: dict) -> None:
    """How much each way of adapting Bielik lowered the test loss."""
    loss = result["test_loss"]
    drops = {name: loss["untuned"] - loss[name] for name in ("examples", "lora")}
    rows = [
        ("Verses in the prompt", drops["examples"], f"{drops['examples']:.3f}", GRAY),
        ("LoRA", drops["lora"], f"{drops['lora']:.3f}", BURGUNDY),
    ]
    subtitle = (
        f"Drop in test loss per character on Beniowski, from {loss['untuned']:.3f} for untuned Bielik 1.5B"
    )
    description = f"{subtitle}. Verses in the prompt: {rows[0][2]}. LoRA: {rows[1][2]}."
    parts = [*panel(24, 68, 712, subtitle, rows, names=160), text(24, 180, "Longer is better.", 13, SOFT)]
    save("bielik_lora", 200, "LoRA helped Bielik more than examples did", description, parts)


def draw_bits(result: dict) -> None:
    """Memory, loss and speed of the tuned model in 16, 8 and 4 bits."""
    versions = result["precision"]
    base = versions["16"]["val_loss"]
    memory = {bits: v["bytes"] / 1e9 for bits, v in versions.items()}
    added = {bits: v["val_loss"] - base for bits, v in versions.items()}
    speed = {bits: statistics.median(v["tokens_per_second"]) for bits, v in versions.items()}

    def rows(values: dict[str, float], form: str) -> list[tuple[str, float, str, str]]:
        return [(f"{bits}-bit", value, format(value, form), BURGUNDY) for bits, value in values.items()]

    parts = [
        *panel(24, 72, 290, "Memory, GB", rows(memory, ".2f"), names=58),
        *panel(338, 72, 190, "Loss added by rounding", rows(added, ".3f"), names=0),
        *panel(552, 72, 190, "Tokens per second", rows(speed, ".1f"), names=0),
        text(24, 218, "Tuned Bielik 1.5B on a Tesla T4. Loss per character, validation cantos.", 13, SOFT),
    ]
    numbers = "; ".join(
        f"{bits}-bit: {memory[bits]:.2f} GB, {added[bits]:.3f} added loss, {speed[bits]:.1f} tokens a second"
        for bits in versions
    )
    save("bielik_bits", 238, "8 bits keep the quality but run slowly, 4 bits lose it", numbers, parts)


def main() -> None:
    result = json.loads((ROOT / "results" / "4_bielik_1.5b.json").read_text(encoding="utf-8"))
    draw_lora(result)
    draw_bits(result)


if __name__ == "__main__":
    main()
