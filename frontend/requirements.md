# Kairos Command Console requirements

## Product
- Build an offline-first command console for a District Collector operating across Marathwada's 76 talukas.
- Provide four stable pages: Overview (`/`), Operations (`/operations`), Validation & brief (`/validation`), and About (`/about`).
- Default view answers which talukas are at risk now, with traceable values and source context.
- Primary surfaces are the mission bar, dekad scrubber, ranked taluka rail, dominant map, context drawer, and evidence strip.

## Interaction
- Horizon control supports Flash (20d), 1-Mo, and 3-Mo.
- Taluka selection updates the rail, map outline, inspector drawer, and evidence strip.
- Context drawer supports Inspector, What-If, Dispatch, Validation, and Brief.
- What-If uses signed rainfall and temperature controls with unit-bearing readouts.
- Dispatch includes fleet size, six reservoir controls, budget, and optimizer result.
- Validation presents benchmark data in a table.
- Brief export supports English and Marathi preview plus CSV/PDF-style downloads.

## Visual
- Deep monsoon-teal surfaces with sea-glass, saffron, coral, and plum-red functional hues.
- Severity categories are Normal, Watch, Moderate, Severe, Extreme and are redundantly encoded with hatch textures.
- No all-caps UI, monospace labels, generic gradients, decorative card shadows, or trailing-arrow CTA copy.
- Responsive behavior prioritizes map readability; phone widths display a landscape/device notice.

## Accessibility
- Keyboard-reachable interactive controls and visible focus rings.
- Unit-bearing values, semantic buttons, labels, and live status feedback.
- Severity meaning remains legible without color through pattern classes and text labels.

## Delivery
- Managed Webdev project, static client-side build, local fixture data, no authentication or backend required for this prototype.
- About page identifies Team Underground Falcons and the four contributors' technical responsibilities.
