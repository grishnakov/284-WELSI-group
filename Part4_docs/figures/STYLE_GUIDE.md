# WeLSI slide and diagram style

Use a white 16:9 canvas, dark text, and light fills. The systolic core diagram is the reference for typography and signal colors. [Editable diagram](welsi-systolic-core.drawio)

## Typography

- Use **Liberation Sans** throughout. Arial is the slide-editor fallback. Use bold for the title, section headings, and block names.
- On a 1536 × 864 canvas, use about 46 px for the title, 30 px for section headings, and 15–20 px for annotations and block names. The small labels in the repeated PE grid can be 10 px.

## Palette

| Role | Fill | Stroke or accent |
| --- | --- | --- |
| Canvas and shared hardware | `#FFFFFF` / `#F5F7FA` | `#AFBBC6` |
| Weight-stationary (WS) | `#EAF5FC` | `#397899` |
| Output-stationary (OS) | `#FBEFF1` | `#9C5165` |
| Runtime control | `#F4F0FA` | `#6D548F` |

Use `#1F2933` for primary text, `#4F5E6D` for secondary text, and `#526475` for shared data arrows. Keep the WS and OS headings visible in grayscale.

Use these fills and borders to color the four tile groups in the same order in the array and the tiling inset.

| Tile | Fill | Border |
| --- | --- | --- |
| 1 | `#DBEFFA` | `#78AECB` |
| 2 | `#EDE2F8` | `#AA8BC5` |
| 3 | `#DDF2E7` | `#7DB69B` |
| 4 | `#F9EDCB` | `#C8A65E` |

The colors group the drawn PE boxes. Each channel tile runs on the full array.

## Diagram conventions

- Snap wire endpoints and bends to a 4 px grid and route them horizontally or vertically. Use solid arrows for data, dots for joined wires, and small bridges where wires cross. Outline PE close-ups in charcoal (`#28323B`). Use dashed purple for control fan-out and dotted gray for a zoom from the array to a PE.
- Use `mode_ctrl` on the overview. Keep control-word bit assignments in the RTL documentation.
- Use circled **×** and **+** for arithmetic, rectangles with clock wedges for registers, and a trapezoid for selecting the south output. Keep circuit symbols inside the PE boxes. Place signal labels and port directions outside, next to the corresponding arrows.
- Keep the west and north inputs and the south outputs in their physical directions. Label the bus widths at the array boundary where they help the reader follow the data.
- Keep an editable `.drawio` source beside each PNG. Export slide figures on white at 2× resolution and check that labels remain readable when scaled to the slide.
