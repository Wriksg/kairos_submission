# Kairos Command Console architecture

## Design direction

Three possible directions were considered: instrument-grade night operations console (0.07), mineral daylight field atlas (0.04), and civic dispatch ledger (0.05). The build chooses the instrument-grade night operations console because it best matches the user's specification and the Collector's high-consequence decision context.

### Design movement
A tactile flight-instrument / Bloomberg-terminal hybrid, softened with public-service typography and mineral colors from the Marathwada landscape.

### Core principles
- Severity color belongs to data, never to decoration.
- The map is the dominant surface; panels behave like equipment bezels.
- Every number carries its unit and source context.
- Motion confirms an action instead of decorating the interface.

### Color philosophy
The revised palette moves from brown-black basalt to a deep monsoon teal ground. Sea-glass teal means capacity and normal hydrology, saffron means sensing and moderate alert, coral means severe soil stress, and plum-red is reserved for the extreme category. Hatches reinforce severity so color is never the only signal.

### Layout paradigm
The experience is split into three stable, bookmarkable pages: Overview for the morning readout, Operations for the ranked rail / full map stage / context drawer, and Validation & brief for model accountability and the paper trail. The Operations page remains a three-band console with a thin mission bar, timeline scrubber, ranked rail / map / drawer, and evidence strip. This is deliberately not a sidebar-plus-card SaaS shell.

### Signature elements
1. A hairline dekad timeline with pinned crisis markers and an irregular sparkline.
2. A quiet topographic map stage built from inline SVG taluka silhouettes, with reservoir hubs as teal beacons.
3. A bottom evidence strip that reads like a diagnostic tray rather than a card grid.

### Interaction philosophy
The console is direct manipulation: choose a taluka, see evidence; change a horizon, see the map restate its data; move a shock slider, see physically consistent readouts; run an optimizer, see routes appear. No generic confirmation modals or decorative hover lifts.

### Animation
Use short cross-fades for state changes, route draw-on for optimizer output, and a measured evidence-strip reveal. Respect reduced motion. Avoid entrance choreography, shimmer, gradients, and bounce.

### Typography system
Public Sans or a system humanist sans for live controls and data. Source Serif 4 is reserved for the printable Collector brief preview. Numerals use tabular lining figures. Marathi uses Noto Sans Devanagari when available.

### Brand essence
A field-ready drought decision instrument for Marathwada's district command rooms, grounded in physical evidence rather than dashboard theater. Personality: exacting, calm, accountable.

### Brand voice
Headlines state the situation. Controls state the action. Example lines: “Latur carries the highest severe-risk probability.” “Move a slider to simulate a shock.”

### Wordmark & logo
The mark is a compact compass aperture: four mineral wedges around a small reservoir point, suggesting sensing, land, water, and dispatch without using a generic pin.

### Signature brand color
Reservoir teal `#1D6E6B`, used as the reliable action and capacity signal.

## Implementation

The interface is a React 18 + Vite multi-page shell with local fixture data for offline-first behavior. The four stable surfaces are Overview, Operations, Validation & brief, and About. State lives in `App.tsx` for this prototype, with severity mapping isolated in `src/lib/severity.ts` so threshold changes remain single-source. The map is an accessible inline SVG visualization with a regional outline, taluka choropleth, compact zoom rail, and map HUD; it can later be replaced with MapLibre/PMTiles without changing the rail or drawer contracts. The About page carries the Underground Falcons team and responsibilities. `public/manus-routes.json` keeps all routes explicit for managed preview.
