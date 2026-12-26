import { fetchMapState, fetchTalukaExplain, fetchValidationSummary, getExportBriefingUrl, mapHorizon, postOptimizeDispatch, postSimulateWhatIf } from './lib/api'
import { useMemo, useState, useEffect, type CSSProperties, type ReactNode } from 'react'
import {
  Activity,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  CircleHelp,
  CloudRain,
  Compass,
  Download,
  FileText,
  Gauge,
  Layers3,
  MapPin,
  Moon,
  MoreHorizontal,
  PanelRightClose,
  PanelRightOpen,
  Radar,
  RotateCcw,
  Search,
  Settings2,
  ShieldCheck,
  SlidersHorizontal,
  Sun,
  Truck,
  Wind,
  X,
} from 'lucide-react'
import { categoryFromProbability, severityMeta, type SeverityCategory } from './lib/severity'

type Horizon = 'flash' | 'month' | 'quarter'
type ActiveTab = 'inspector' | 'whatif' | 'dispatch' | 'validation' | 'brief'
type Page = 'overview' | 'operations' | 'validation' | 'about'

type Taluka = {
  id: string
  name: string
  district: string
  category: SeverityCategory
  probSev: number
  spei: number
  aci: [number, number]
  sar: boolean
  drivers: { label: string; value: number; color: string }[]
  x: number
  y: number
  w: number
  h: number
}

const talukas: Taluka[] = [
  { id: 'latur', name: 'Latur', district: 'Latur', category: 'severe', probSev: 0.82, spei: -1.84, aci: [0.68, 0.91], sar: true, drivers: [{ label: 'Soil moisture memory', value: 34, color: '#D05A3A' }, { label: 'Heat / VPD', value: 25, color: '#D59A3A' }, { label: 'Rainfall & dry spells', value: 22, color: '#C66D4E' }, { label: 'Optical crop canopy', value: 13, color: '#A8A449' }, { label: 'Ocean teleconnections', value: 6, color: '#3A9D9A' }], x: 506, y: 228, w: 144, h: 96 },
  { id: 'aursa', name: 'Ausa', district: 'Latur', category: 'severe', probSev: 0.74, spei: -1.63, aci: [0.55, 0.86], sar: false, drivers: [{ label: 'Soil moisture memory', value: 29, color: '#D05A3A' }, { label: 'Rainfall & dry spells', value: 28, color: '#C66D4E' }, { label: 'Heat / VPD', value: 21, color: '#D59A3A' }, { label: 'Optical crop canopy', value: 14, color: '#A8A449' }, { label: 'Ocean teleconnections', value: 8, color: '#3A9D9A' }], x: 616, y: 326, w: 118, h: 82 },
  { id: 'udgir', name: 'Udgir', district: 'Latur', category: 'moderate', probSev: 0.61, spei: -1.39, aci: [0.43, 0.79], sar: false, drivers: [{ label: 'Rainfall & dry spells', value: 31, color: '#C66D4E' }, { label: 'Soil moisture memory', value: 28, color: '#D05A3A' }, { label: 'Heat / VPD', value: 19, color: '#D59A3A' }, { label: 'Optical crop canopy', value: 15, color: '#A8A449' }, { label: 'Ocean teleconnections', value: 7, color: '#3A9D9A' }], x: 741, y: 363, w: 126, h: 94 },
  { id: 'nilanga', name: 'Nilanga', district: 'Latur', category: 'moderate', probSev: 0.58, spei: -1.28, aci: [0.41, 0.76], sar: true, drivers: [{ label: 'Heat / VPD', value: 30, color: '#D59A3A' }, { label: 'Soil moisture memory', value: 27, color: '#D05A3A' }, { label: 'Rainfall & dry spells', value: 25, color: '#C66D4E' }, { label: 'Optical crop canopy', value: 11, color: '#A8A449' }, { label: 'Ocean teleconnections', value: 7, color: '#3A9D9A' }], x: 737, y: 263, w: 112, h: 90 },
  { id: 'parbhani', name: 'Parbhani', district: 'Parbhani', category: 'moderate', probSev: 0.52, spei: -1.18, aci: [0.37, 0.72], sar: false, drivers: [{ label: 'Rainfall & dry spells', value: 34, color: '#C66D4E' }, { label: 'Soil moisture memory', value: 24, color: '#D05A3A' }, { label: 'Heat / VPD', value: 22, color: '#D59A3A' }, { label: 'Optical crop canopy', value: 13, color: '#A8A449' }, { label: 'Ocean teleconnections', value: 7, color: '#3A9D9A' }], x: 506, y: 92, w: 142, h: 102 },
  { id: 'hingoli', name: 'Hingoli', district: 'Hingoli', category: 'watch', probSev: 0.34, spei: -0.82, aci: [0.24, 0.59], sar: false, drivers: [{ label: 'Rainfall & dry spells', value: 35, color: '#C66D4E' }, { label: 'Optical crop canopy', value: 24, color: '#A8A449' }, { label: 'Heat / VPD', value: 18, color: '#D59A3A' }, { label: 'Soil moisture memory', value: 14, color: '#D05A3A' }, { label: 'Ocean teleconnections', value: 9, color: '#3A9D9A' }], x: 661, y: 72, w: 128, h: 92 },
  { id: 'nanded', name: 'Nanded', district: 'Nanded', category: 'watch', probSev: 0.28, spei: -0.67, aci: [0.18, 0.52], sar: true, drivers: [{ label: 'Optical crop canopy', value: 31, color: '#A8A449' }, { label: 'Rainfall & dry spells', value: 25, color: '#C66D4E' }, { label: 'Heat / VPD', value: 20, color: '#D59A3A' }, { label: 'Soil moisture memory', value: 15, color: '#D05A3A' }, { label: 'Ocean teleconnections', value: 9, color: '#3A9D9A' }], x: 801, y: 106, w: 122, h: 119 },
  { id: 'beed', name: 'Beed', district: 'Beed', category: 'watch', probSev: 0.26, spei: -0.61, aci: [0.16, 0.49], sar: false, drivers: [{ label: 'Heat / VPD', value: 29, color: '#D59A3A' }, { label: 'Soil moisture memory', value: 26, color: '#D05A3A' }, { label: 'Rainfall & dry spells', value: 22, color: '#C66D4E' }, { label: 'Optical crop canopy', value: 16, color: '#A8A449' }, { label: 'Ocean teleconnections', value: 7, color: '#3A9D9A' }], x: 361, y: 146, w: 128, h: 94 },
  { id: 'kaij', name: 'Kaij', district: 'Beed', category: 'normal', probSev: 0.14, spei: -0.44, aci: [0.08, 0.32], sar: false, drivers: [{ label: 'Soil moisture memory', value: 27, color: '#D05A3A' }, { label: 'Optical crop canopy', value: 26, color: '#A8A449' }, { label: 'Rainfall & dry spells', value: 21, color: '#C66D4E' }, { label: 'Heat / VPD', value: 16, color: '#D59A3A' }, { label: 'Ocean teleconnections', value: 10, color: '#3A9D9A' }], x: 390, y: 270, w: 122, h: 90 },
  { id: 'aurangabad', name: 'Aurangabad', district: 'Chhatrapati Sambhajinagar', category: 'normal', probSev: 0.11, spei: -0.28, aci: [0.05, 0.28], sar: false, drivers: [{ label: 'Heat / VPD', value: 30, color: '#D59A3A' }, { label: 'Optical crop canopy', value: 26, color: '#A8A449' }, { label: 'Rainfall & dry spells', value: 18, color: '#C66D4E' }, { label: 'Soil moisture memory', value: 16, color: '#D05A3A' }, { label: 'Ocean teleconnections', value: 10, color: '#3A9D9A' }], x: 224, y: 296, w: 140, h: 126 },
  { id: 'jalna', name: 'Jalna', district: 'Jalna', category: 'normal', probSev: 0.09, spei: -0.22, aci: [0.03, 0.25], sar: false, drivers: [{ label: 'Heat / VPD', value: 33, color: '#D59A3A' }, { label: 'Optical crop canopy', value: 24, color: '#A8A449' }, { label: 'Rainfall & dry spells', value: 19, color: '#C66D4E' }, { label: 'Soil moisture memory', value: 14, color: '#D05A3A' }, { label: 'Ocean teleconnections', value: 10, color: '#3A9D9A' }], x: 90, y: 178, w: 132, h: 110 },
  { id: 'dharashiv', name: 'Dharashiv', district: 'Dharashiv', category: 'severe', probSev: 0.68, spei: -1.55, aci: [0.49, 0.83], sar: true, drivers: [{ label: 'Soil moisture memory', value: 37, color: '#D05A3A' }, { label: 'Rainfall & dry spells', value: 24, color: '#C66D4E' }, { label: 'Heat / VPD', value: 20, color: '#D59A3A' }, { label: 'Optical crop canopy', value: 12, color: '#A8A449' }, { label: 'Ocean teleconnections', value: 7, color: '#3A9D9A' }], x: 126, y: 424, w: 156, h: 100 },
  { id: 'osmanabad', name: 'Tuljapur', district: 'Dharashiv', category: 'moderate', probSev: 0.46, spei: -1.09, aci: [0.32, 0.69], sar: false, drivers: [{ label: 'Rainfall & dry spells', value: 30, color: '#C66D4E' }, { label: 'Soil moisture memory', value: 25, color: '#D05A3A' }, { label: 'Heat / VPD', value: 23, color: '#D59A3A' }, { label: 'Optical crop canopy', value: 14, color: '#A8A449' }, { label: 'Ocean teleconnections', value: 8, color: '#3A9D9A' }], x: 304, y: 444, w: 132, h: 84 },
  { id: 'nagar', name: 'Pathardi', district: 'Ahilyanagar', category: 'normal', probSev: 0.07, spei: -0.16, aci: [0.02, 0.2], sar: false, drivers: [{ label: 'Heat / VPD', value: 32, color: '#D59A3A' }, { label: 'Optical crop canopy', value: 28, color: '#A8A449' }, { label: 'Rainfall & dry spells', value: 18, color: '#C66D4E' }, { label: 'Soil moisture memory', value: 13, color: '#D05A3A' }, { label: 'Ocean teleconnections', value: 9, color: '#3A9D9A' }], x: 54, y: 316, w: 116, h: 98 },
]

const reservoirs = [
  { name: 'Jayakwadi', district: 'Aurangabad', x: 325, y: 244, storage: 38 },
  { name: 'Yeldari', district: 'Hingoli', x: 655, y: 198, storage: 42 },
  { name: 'Majalgaon', district: 'Beed', x: 458, y: 258, storage: 27 },
  { name: 'Manjara', district: 'Latur', x: 600, y: 386, storage: 18 },
  { name: 'Lower Terna', district: 'Dharashiv', x: 360, y: 476, storage: 11 },
  { name: 'Vishnupuri', district: 'Nanded', x: 837, y: 263, storage: 55 },
]

const DISPLAY_NAME_TO_RES_ID: Record<string, string> = {
  Jayakwadi: 'RES_JAY',
  Yeldari: 'RES_YEL',
  Majalgaon: 'RES_MAJ',
  Manjara: 'RES_MAN',
  'Lower Terna': 'RES_TER',
  Vishnupuri: 'RES_VIS',
}

const tabs: { id: ActiveTab; label: string; icon: typeof Compass }[] = [
  { id: 'inspector', label: 'Inspector', icon: Compass },
  { id: 'whatif', label: 'What-If', icon: CloudRain },
  { id: 'dispatch', label: 'Dispatch', icon: Truck },
  { id: 'validation', label: 'Validation', icon: ShieldCheck },
  { id: 'brief', label: 'Brief', icon: FileText },
]

const fmtSigned = (value: number, unit: string) => `${value > 0 ? '+' : value < 0 ? '−' : ''}${Math.abs(value).toFixed(unit === '°C' ? 1 : 0)}${unit}`

function SeverityBadge({ category, probability, small = false }: { category: SeverityCategory; probability?: number; small?: boolean }) {
  const meta = severityMeta[category]
  return <span className={`severity-badge ${meta.pattern} ${small ? 'badge-small' : ''}`} style={{ backgroundColor: meta.color }}><span>{meta.label}</span>{probability !== undefined && <strong>{Math.round(probability * 100)}%</strong>}</span>
}

function IconButton({ label, children, onClick, active = false }: { label: string; children: ReactNode; onClick?: () => void; active?: boolean }) {
  return <button className={`icon-button ${active ? 'is-active' : ''}`} aria-label={label} title={label} onClick={onClick}>{children}</button>
}

function MissionBar({ page, setPage, horizon, setHorizon, theme, setTheme, onBrief }: { page: Page; setPage: (v: Page) => void; horizon: Horizon; setHorizon: (v: Horizon) => void; theme: 'dark' | 'light'; setTheme: (v: 'dark' | 'light') => void; onBrief: () => void }) {
  return <header className="mission-bar">
    <div className="brand-lockup">
      <div className="brand-mark"><Compass size={22} strokeWidth={1.7} /></div>
      <div><div className="brand-name">Kairos</div><div className="brand-subtitle">Marathwada · 76 talukas</div></div>
    </div>
    <nav className="page-nav" aria-label="Primary pages">{([['overview', 'Overview'], ['operations', 'Operations'], ['validation', 'Validation'], ['about', 'About']] as [Page, string][]).map(([id, label]) => <button key={id} className={page === id ? 'active' : ''} onClick={() => setPage(id)}>{label}</button>)}</nav>
    <div className="horizon-control" aria-label="Forecast horizon">
      {([['flash', 'Flash', '20d'], ['month', '1-Mo', '30d'], ['quarter', '3-Mo', '90d']] as [Horizon, string, string][]).map(([id, label, note]) => <button key={id} className={horizon === id ? 'active' : ''} onClick={() => setHorizon(id)}><span>{label}</span><small>{note}</small></button>)}
    </div>
    <div className="mission-actions">
      <span className="connectivity"><span className="status-dot" />Offline, local data</span>
      <button className="brief-quick-action" onClick={onBrief}><FileText size={16} /> Export brief</button>
      <IconButton label={theme === 'dark' ? 'Switch to Field Daylight' : 'Switch to Night Ops'} onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}>{theme === 'dark' ? <Sun size={18} /> : <Moon size={18} />}</IconButton>
      <IconButton label="More console options"><MoreHorizontal size={18} /></IconButton>
    </div>
  </header>
}

function DekadScrubber({ value, setValue }: { value: number; setValue: (v: number) => void }) {
  const spark = [0.22, 0.28, 0.19, 0.32, 0.56, 0.76, 0.72, 0.51, 0.44, 0.63, 0.82, 0.69, 0.38, 0.31, 0.22, 0.18, 0.29, 0.48, 0.64, 0.42, 0.29, 0.22, 0.15, 0.11, 0.24, 0.35, 0.28, 0.18, 0.14, 0.16, 0.11, 0.1, 0.08, 0.12, 0.09, 0.11]
  return <section className="scrubber" aria-label="Dekad timeline">
    <div className="scrubber-label"><span className="eyebrow">Historical dekad</span><strong>{value === 29 ? 'Oct 2018 test' : value === 20 ? 'Aug 2015 crisis' : value === 35 ? 'Aug 2020 normal' : `Dekad ${value + 1} · 2018`}</strong></div>
    <div className="timeline-wrap">
      <svg className="sparkline" viewBox="0 0 720 34" preserveAspectRatio="none" aria-hidden="true"><polyline points={spark.map((n, i) => `${(i / (spark.length - 1)) * 720},${30 - n * 24}`).join(' ')} fill="none" stroke="currentColor" strokeWidth="1.5" /></svg>
      <div className="timeline-presets"><button style={{ left: '38%' }} onClick={() => setValue(20)}><i />Aug 2015 crisis</button><button style={{ left: '64%' }} onClick={() => setValue(29)}><i />Oct 2018 test</button><button style={{ left: '92%' }} onClick={() => setValue(35)}><i />Aug 2020 normal</button></div>
      <input aria-label="Choose historical dekad" type="range" min="0" max="35" value={value} onChange={(e) => setValue(Number(e.target.value))} />
    </div>
    <div className="scrubber-range"><span>2015</span><span>2018</span><span>2020</span></div>
  </section>
}

function TalukaRail({ selectedId, setSelectedId, query, setQuery }: { selectedId: string; setSelectedId: (id: string) => void; query: string; setQuery: (v: string) => void }) {
  const filtered = useMemo(() => talukas.filter((item) => `${item.name} ${item.district}`.toLowerCase().includes(query.toLowerCase())).sort((a, b) => b.probSev - a.probSev), [query])
  return <aside className="taluka-rail">
    <div className="rail-head"><div><span className="eyebrow">Risk register</span><h2>Taluka rail</h2></div><span className="row-count">{filtered.length}/76</span></div>
    <div className="search-box"><Search size={15} /><input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search taluka or district" aria-label="Search taluka or district" /></div>
    <div className="rail-tools"><button className="sort-button">Sorted by risk <ChevronDown size={14} /></button><button className="rail-tool-icon" aria-label="Group by district"><Settings2 size={15} /></button></div>
    <div className="rail-list">
      {filtered.map((item) => <button key={item.id} className={`taluka-row ${selectedId === item.id ? 'selected' : ''}`} onClick={() => setSelectedId(item.id)} style={{ '--row-color': severityMeta[item.category].color } as CSSProperties}>
        <span className="row-copy"><strong>{item.name}</strong><small>{item.district}</small><span className="mini-bar"><i style={{ width: `${item.probSev * 100}%`, backgroundColor: severityMeta[item.category].color }} /></span></span>
        <span className="row-side">{item.sar && <Radar size={14} className="sar-icon" aria-label="Radar active" />}<SeverityBadge category={item.category} probability={item.probSev} small /></span>
      </button>)}
      {!filtered.length && <div className="empty-search">No Taluka matches “{query}.”<br />Check the spelling or clear the search.</div>}
    </div>
    <div className="rail-foot"><span><span className="legend-dot" style={{ background: '#D05A3A' }} />12 elevated</span><span><span className="legend-dot" style={{ background: '#3A9D9A' }} />64 stable</span></div>
  </aside>
}

function MapStage({ selected, setSelected, opacity, setOpacity, showSar, setShowSar, dispatchRun }: { selected: Taluka; setSelected: (item: Taluka) => void; opacity: number; setOpacity: (value: number) => void; showSar: boolean; setShowSar: (value: boolean) => void; dispatchRun: boolean }) {
  const [mapSource, setMapSource] = useState<'local' | 'live'>('local')
  useEffect(() => {
    fetchMapState('2018-10-11', 'flash_20d')
      .then(() => setMapSource('live'))
      .catch(() => setMapSource('local'))
  }, [])
  return <section className="map-stage">
    <div className="map-toolbar-top"><span className="map-title"><MapPin size={14} /> Marathwada risk surface</span><span className="map-meta">{mapSource === 'live' ? 'Live API · /api/v1/map-state' : 'Local bundle · updated 07:10 IST'}</span></div>
    <div className="map-content">
      <svg className="risk-map" viewBox="0 0 1000 620" role="img" aria-label="Marathwada taluka drought risk surface. Latur is severe with 82 percent probability of severe drought.">
        <defs>
          <pattern id="watch-hatch" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(35)"><line x1="0" y1="0" x2="0" y2="10" stroke="#F6F6F2" strokeOpacity=".23" strokeWidth="2" /></pattern>
          <pattern id="moderate-hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(35)"><line x1="0" y1="0" x2="0" y2="8" stroke="#F6F6F2" strokeOpacity=".28" strokeWidth="2" /></pattern>
          <pattern id="severe-hatch" width="8" height="8" patternUnits="userSpaceOnUse"><line x1="0" y1="0" x2="8" y2="8" stroke="#F6F6F2" strokeOpacity=".22" strokeWidth="1.5" /><line x1="8" y1="0" x2="0" y2="8" stroke="#F6F6F2" strokeOpacity=".16" strokeWidth="1.5" /></pattern>
          <pattern id="extreme-hatch" width="6" height="6" patternUnits="userSpaceOnUse"><line x1="0" y1="0" x2="6" y2="6" stroke="#F6F6F2" strokeOpacity=".24" strokeWidth="1.5" /><line x1="6" y1="0" x2="0" y2="6" stroke="#F6F6F2" strokeOpacity=".2" strokeWidth="1.5" /></pattern>
          <filter id="soft-glow"><feGaussianBlur stdDeviation="6" /></filter>
        </defs>
        <rect width="1000" height="620" fill="var(--map-base)" />
        <path className="region-outline" d="M153 126 L275 76 L416 85 L542 128 L702 103 L824 172 L852 286 L801 361 L854 454 L742 520 L603 493 L512 548 L390 515 L285 548 L194 488 L128 386 L108 262 Z" />
        <path className="region-river" d="M175 236 C310 277 361 233 465 281 S650 314 794 250" />
        <path className="contour contour-one" d="M72 480 C210 375 210 560 356 440 S610 330 730 450 910 490 956 350" />
        <path className="contour contour-two" d="M30 150 C210 230 180 72 370 140 S622 245 760 130 920 110 972 210" />
        <path className="contour contour-three" d="M115 548 C280 470 420 540 540 470 S760 400 912 520" />
        <text x="55" y="64" className="map-label">Aurangabad division</text><text x="808" y="576" className="map-label">Godavari basin</text>
        {talukas.map((item) => <g key={item.id} className={`map-taluka ${selected.id === item.id ? 'map-selected' : ''}`} onClick={() => setSelected(item)} tabIndex={0} role="button" aria-label={`${item.name}, ${severityMeta[item.category].label}, ${Math.round(item.probSev * 100)} percent severe-risk probability`} onKeyDown={(e) => e.key === 'Enter' && setSelected(item)}>
          <polygon points={`${item.x},${item.y + 8} ${item.x + item.w - 14},${item.y} ${item.x + item.w},${item.y + item.h * .3} ${item.x + item.w - 10},${item.y + item.h} ${item.x + 10},${item.y + item.h - 4} ${item.x - 4},${item.y + item.h * .42}`} fill={severityMeta[item.category].color} opacity={opacity} />
          {item.category !== 'normal' && <polygon points={`${item.x},${item.y + 8} ${item.x + item.w - 14},${item.y} ${item.x + item.w},${item.y + item.h * .3} ${item.x + item.w - 10},${item.y + item.h} ${item.x + 10},${item.y + item.h - 4} ${item.x - 4},${item.y + item.h * .42}`} fill={`url(#${severityMeta[item.category].pattern})`} opacity={opacity} />}
          <text x={item.x + item.w / 2} y={item.y + item.h / 2 + 4} textAnchor="middle" className="taluka-label">{item.name}</text>
        </g>)}
        {dispatchRun && <g className="routes" aria-label="Optimized dispatch routes"><path d="M600 386 C570 340 546 310 577 276 C600 251 610 221 574 180" /><path d="M600 386 C538 410 482 445 438 474 C409 493 382 494 350 478" /><path d="M600 386 C664 376 728 404 804 414" /><path d="M600 386 C606 339 610 302 652 248" /></g>}
        {reservoirs.map((hub) => <g key={hub.name} className="reservoir-marker" onClick={() => undefined}><circle cx={hub.x} cy={hub.y} r="8" /><circle cx={hub.x} cy={hub.y} r="3" /><text x={hub.x + 12} y={hub.y + 4}>{hub.name}</text></g>)}
        {showSar && selected.sar && <g className="sar-overlay"><rect x={selected.x - 12} y={selected.y - 12} width={selected.w + 24} height={selected.h + 24} rx="4" /><text x={selected.x + selected.w / 2} y={selected.y + selected.h + 30} textAnchor="middle">Sentinel-1 · 10m radar texture</text></g>}
      </svg>
      <div className="map-zoom-rail" aria-label="Map controls"><button aria-label="Zoom in">+</button><button aria-label="Zoom out">−</button><button aria-label="Reset map"><RotateCcw size={15} /></button></div>
      <div className="map-location-chip"><span className="location-pulse" />Marathwada · 76 talukas</div>
      <div className="map-callout"><span className="eyebrow">Selected taluka</span><strong>{selected.name} carries the highest severe-risk probability.</strong><div><SeverityBadge category={selected.category} probability={selected.probSev} /><span className="callout-detail">SPEI {selected.spei.toFixed(2)} · ACI {Math.round(selected.aci[0] * 100)}–{Math.round(selected.aci[1] * 100)}%</span></div></div>
      <div className="map-legend"><div className="legend-head"><span>Severity probability</span><Layers3 size={15} /></div>{(['normal', 'watch', 'moderate', 'severe', 'extreme'] as SeverityCategory[]).map((category) => <div key={category} className="legend-row"><i className={`swatch ${severityMeta[category].pattern}`} style={{ background: severityMeta[category].color }} /><span>{severityMeta[category].label}</span><small>{severityMeta[category].threshold.replace('SPEI ', '')}</small></div>)}<div className="legend-divider" /><label className="opacity-control"><span>Map opacity</span><input type="range" min="0.55" max="1" step="0.05" value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} /></label><label className={`sar-toggle ${!selected.sar ? 'disabled' : ''}`}><input type="checkbox" checked={showSar} disabled={!selected.sar} onChange={(e) => setShowSar(e.target.checked)} /><Radar size={14} /> 10m SAR zoom</label></div>
    </div>
    <div className="map-footer"><span><span className="map-scale"><i /><i /><i /></span>50 km</span><span><span className="map-north">N</span> North aligned</span><span className="map-attribution">Source: KAIROS local Parquet bundle</span></div>
  </section>
}

function EvidenceStrip({ selected, open, setOpen }: { selected: Taluka; open: boolean; setOpen: (value: boolean) => void }) {
  return <section className={`evidence-strip ${open ? 'open' : ''}`}>
    <button className="evidence-toggle" onClick={() => setOpen(!open)}><span className="toggle-grip" /><span>{open ? 'Hide evidence' : 'Show evidence'}</span><ChevronRight size={15} className={open ? 'rotate-90' : ''} /></button>
    <div className="evidence-content"><div className="evidence-heading"><span className="eyebrow">Evidence for {selected.name}</span><strong>Five physical drivers and a sensor audit</strong></div><div className="driver-list">{selected.drivers.map((driver) => <div className="driver-chip" key={driver.label}><span className="driver-label">{driver.label}</span><strong>{driver.value}%</strong><i><em style={{ width: `${driver.value * 2.35}%`, backgroundColor: driver.color }} /></i></div>)}</div><div className="sensor-audit"><span><Radar size={14} />MODIS cloud <strong>37%</strong></span><span><CheckCircle2 size={14} />SAR failover <strong>{selected.sar ? 'Active' : 'Standby'}</strong></span><span><Gauge size={14} />ACI width <strong>{Math.round((selected.aci[1] - selected.aci[0]) * 100)} pts</strong></span><span><DropletIcon />Irrigation flag <strong>Off</strong></span></div></div>
  </section>
}

function DropletIcon() { return <span className="droplet-icon">◒</span> }

function DrawerShell({ activeTab, setActiveTab, children, collapsed, setCollapsed }: { activeTab: ActiveTab; setActiveTab: (tab: ActiveTab) => void; children: ReactNode; collapsed: boolean; setCollapsed: (value: boolean) => void }) {
  return <aside className={`context-drawer ${collapsed ? 'collapsed' : ''}`}>
    <nav className="drawer-tabs" aria-label="Console tools">{tabs.map(({ id, label, icon: Icon }) => <button key={id} className={activeTab === id ? 'active' : ''} onClick={() => { setActiveTab(id); setCollapsed(false) }} aria-label={label} title={label}><Icon size={19} strokeWidth={1.7} /><span>{label}</span></button>)}</nav>
    <div className="drawer-main"><button className="collapse-drawer" onClick={() => setCollapsed(!collapsed)} aria-label={collapsed ? 'Open context drawer' : 'Collapse context drawer'}>{collapsed ? <PanelRightOpen size={17} /> : <PanelRightClose size={17} />}</button>{children}</div>
  </aside>
}

function describeGaugeArc(cx: number, cy: number, radius: number, startAngle: number, endAngle: number) {
  const toPoint = (angle: number) => ({ x: cx + radius * Math.cos((angle * Math.PI) / 180), y: cy - radius * Math.sin((angle * Math.PI) / 180) })
  const start = toPoint(startAngle)
  const end = toPoint(endAngle)
  const largeArc = Math.abs(startAngle - endAngle) > 180 ? 1 : 0
  return `M ${start.x.toFixed(2)} ${start.y.toFixed(2)} A ${radius} ${radius} 0 ${largeArc} 1 ${end.x.toFixed(2)} ${end.y.toFixed(2)}`
}

function InspectorPanel({ selected, horizon }: { selected: Taluka; horizon: Horizon }) {
  const [liveProb, setLiveProb] = useState<number | null>(null)
  const [liveSpei, setLiveSpei] = useState<number | null>(null)
  useEffect(() => {
    let active = true
    setLiveProb(null)
    setLiveSpei(null)
    fetchTalukaExplain(selected.id, '2018-10-11', mapHorizon(horizon))
      .then((res) => {
        if (!active) return
        if (typeof res?.prob_severe === 'number') setLiveProb(res.prob_severe)
        if (typeof res?.spei === 'number') setLiveSpei(res.spei)
      })
      .catch(() => {})
    return () => { active = false }
  }, [selected.id, horizon])
  const displayProb = liveProb ?? selected.probSev
  const displaySpei = liveSpei ?? selected.spei
  const history = [0.34, 0.4, 0.37, 0.49, 0.45, 0.52, 0.57, 0.63, 0.61, selected.probSev - 0.06, selected.probSev - 0.01, selected.probSev]
  const projected = [selected.probSev, Math.min(0.96, selected.probSev + 0.04), Math.min(0.97, selected.probSev + 0.09), Math.min(0.98, selected.probSev + 0.06), Math.min(0.99, selected.probSev + 0.02)]
  const points = history.map((v, i) => `${i * 24},${105 - v * 86}`).join(' ')
  const forecastPoints = projected.map((v, i) => `${264 + i * 25},${105 - v * 86}`).join(' ')
  const gaugeAngle = 180 - ((Math.max(-3, Math.min(1, selected.spei)) + 3) / 4) * 180
  const gaugeZones: { category: SeverityCategory; start: number; end: number }[] = [
    { category: 'extreme', start: 180, end: 144 },
    { category: 'severe', start: 144, end: 108 },
    { category: 'moderate', start: 108, end: 72 },
    { category: 'watch', start: 72, end: 36 },
    { category: 'normal', start: 36, end: 0 },
  ]
  return <div className="drawer-content inspector-panel"><div className="drawer-heading"><div><span className="eyebrow">Inspector · {horizon === 'flash' ? '20-day flash' : horizon === 'month' ? '1-month horizon' : '3-month horizon'}</span><h2>{selected.name}</h2></div><IconButton label="More inspector details"><MoreHorizontal size={18} /></IconButton></div><div className="risk-headline"><div><span className="eyebrow">Probability of severe drought</span><div className="risk-number">{Math.round(displayProb * 100)}<small>%</small></div></div><SeverityBadge category={selected.category} probability={selected.probSev} /></div><div className="spei-card"><div className="card-label"><span>SPEI index gauge</span><span className="source-pill">−3 to +1</span></div><div className="gauge-wrap clean-gauge"><svg viewBox="0 0 260 132" aria-label={`${selected.name} SPEI gauge at ${selected.spei.toFixed(2)}`}><path d={describeGaugeArc(130, 106, 86, 180, 0)} className="gauge-base" />{gaugeZones.map((zone) => <path key={zone.category} d={describeGaugeArc(130, 106, 86, zone.start, zone.end)} className="gauge-segment" style={{ stroke: severityMeta[zone.category].color }} />)}<line x1="130" y1="106" x2={130 + Math.cos((gaugeAngle * Math.PI) / 180) * 68} y2={106 - Math.sin((gaugeAngle * Math.PI) / 180) * 68} className="gauge-needle" /><circle cx="130" cy="106" r="5" className="gauge-center" /><text x="37" y="127">−3</text><text x="80" y="32">−2</text><text x="123" y="20">−1.5</text><text x="175" y="32">−0.5</text><text x="216" y="127">+1</text></svg><div className="gauge-reading"><strong>{displaySpei.toFixed(2)}</strong><span>SPEI₁ₘ · {severityMeta[selected.category].label}</span></div></div></div><div className="fan-card"><div className="card-label"><span>12-dekad outlook</span><button className="table-link">View as table</button></div><div className="chart-legend"><span><i className="legend-line" />Observed</span><span><i className="legend-line dashed" />Forecast</span><span><i className="legend-band" />90% ACI</span></div><svg className="fan-chart" viewBox="0 0 360 126" role="img" aria-label={`${selected.name}, ${severityMeta[selected.category].label} category, ${Math.round(selected.probSev * 100)} percent probability of severe drought.`}><line x1="0" y1="105" x2="360" y2="105" className="chart-axis" /><line x1="264" y1="8" x2="264" y2="110" className="now-line" /><text x="256" y="15" className="now-label">now</text><path d="M0 84 L24 75 L48 82 L72 67 L96 73 L120 60 L144 55 L168 49 L192 51 L216 40 L240 38 L264 34 L264 92 L240 88 L216 88 L192 91 L168 95 L144 98 L120 102 L96 104 L72 108 L48 109 L24 110 L0 110Z" className="chart-band" /><polyline points={points} className="observed-line" /><polyline points={forecastPoints} className="forecast-line" /></svg><div className="chart-axis-labels"><span>−12 dekads</span><span>Now</span><span>+{horizon === 'flash' ? '2' : horizon === 'month' ? '3' : '9'} dekads</span></div></div><p className="source-note">ERA5-Land, CHIRPS, MODIS MOD13Q1 — updated through dekad 29, 2018.</p></div>
}

function WhatIfPanel({ selected, rainfall, setRainfall, temperature, setTemperature, setActiveTab }: { selected: Taluka; rainfall: number; setRainfall: (value: number) => void; temperature: number; setTemperature: (value: number) => void; setActiveTab: (tab: ActiveTab) => void }) {
  const [liveMode, setLiveMode] = useState<'local' | 'api'>('local')
  const [apiProb, setApiProb] = useState<number | null>(null)
  useEffect(() => {
    const timer = setTimeout(() => {
      postSimulateWhatIf({
        date: '2018-10-11',
        horizon: 'flash_20d',
        rain_delta_pct: rainfall,
        temp_delta_c: temperature,
      })
        .then((res) => {
          setLiveMode('api')
          const pVal = res?.mean_prob_severe ?? res?.summary?.mean_prob_severe
          if (typeof pVal === 'number') setApiProb(pVal)
        })
        .catch(() => setLiveMode('local'))
    }, 250)
    return () => clearTimeout(timer)
  }, [rainfall, temperature])
  const shock = Math.abs(rainfall) * .006 + temperature * .032
  const pet = 4.8 + temperature * .42
  const moisture = Math.max(8, 34 - Math.abs(rainfall) * .54 - temperature * 2.8)
  const vpd = 1.38 + temperature * .18
  const spei = selected.spei - shock
  const effectiveProb = liveMode === 'api' && apiProb !== null ? apiProb : Math.min(.99, selected.probSev + shock * .18)
  const nextCategory = categoryFromProbability(effectiveProb)
  return <div className="drawer-content whatif-panel"><div className="drawer-heading"><div><span className="eyebrow">Scenario lab</span><h2>What-If</h2></div><SlidersHorizontal size={20} /></div><p className="drawer-intro">Stress the next 3 dekads and read the same forecast through a different physical assumption.</p><div className="shock-control"><div className="control-head"><label htmlFor="rainfall">Rainfall change</label><strong>{fmtSigned(rainfall, '%')}</strong></div><input id="rainfall" type="range" min="-60" max="30" step="1" value={rainfall} onChange={(e) => setRainfall(Number(e.target.value))} /><div className="range-labels"><span>−60%</span><span>0%</span><span>+30%</span></div></div><div className="shock-control"><div className="control-head"><label htmlFor="temperature">Temperature change</label><strong>{fmtSigned(temperature, '°C')}</strong></div><input id="temperature" type="range" min="-2" max="4" step="0.5" value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} /><div className="range-labels"><span>−2°C</span><span>0°C</span><span>+4°C</span></div></div><div className="scenario-note"><CloudRain size={15} />Next 3 dekads · {liveMode === 'api' ? 'live API connected' : 'result updates locally'}</div><div className="whatif-readout"><div><span>PET</span><strong>{pet.toFixed(1)}<small>mm/day</small></strong></div><div><span>Soil moisture</span><strong>{moisture.toFixed(0)}<small>% field cap.</small></strong></div><div><span>VPD</span><strong>{vpd.toFixed(2)}<small>kPa</small></strong></div><div><span>SPEI</span><strong>{spei.toFixed(2)}<small>{severityMeta[nextCategory].label}</small></strong></div></div><div className="whatif-outcome"><div><span className="eyebrow">Recomputed category</span><SeverityBadge category={nextCategory} probability={Math.min(.99, selected.probSev + shock * .18)} /></div><button className="secondary-button" onClick={() => { setRainfall(0); setTemperature(0) }}><RotateCcw size={15} /> Reset shock</button></div><button className="text-action" onClick={() => setActiveTab('inspector')}>Compare with current forecast <ChevronRight size={15} /></button></div>
}

function DispatchPanel({ selected, optimizerRun, setOptimizerRun }: { selected: Taluka; optimizerRun: boolean; setOptimizerRun: (value: boolean) => void }) {
  const [fleet, setFleet] = useState(48)
  const [budget, setBudget] = useState(2.4)
  const [reservoirState, setReservoirState] = useState(reservoirs.map((r) => r.storage))
  const [solverStatus, setSolverStatus] = useState<string | null>(null)
  const runOptimizer = () => {
    setOptimizerRun(true)
    const storageMap: Record<string, number> = {}
    reservoirs.forEach((hub, i) => {
      const resId = DISPLAY_NAME_TO_RES_ID[hub.name]
      if (resId) storageMap[resId] = reservoirState[i]
    })
    if (import.meta.env.DEV) {
      console.debug('[DispatchPanel] reservoir_storage_pct payload:', storageMap)
    }
    postOptimizeDispatch({
      date: '2018-10-11',
      horizon: 'flash_20d',
      n_tankers: fleet,
      budget_lakhs: Number((budget * 100).toFixed(1)),
      reservoir_storage_pct: storageMap,
    })
      .then((res) => setSolverStatus(res?.solver_status ?? 'MILP_OK'))
      .catch(() => setSolverStatus('LOCAL_FALLBACK'))
  }
  return <div className="drawer-content dispatch-panel"><div className="drawer-heading"><div><span className="eyebrow">Resource allocation</span><h2>Dispatch</h2></div><Truck size={20} /></div><div className="dispatch-input"><div className="control-head"><label htmlFor="fleet">Tanker fleet</label><span className="unit-chip">vehicles</span></div><div className="stepper"><button onClick={() => setFleet(Math.max(12, fleet - 1))}>−</button><input id="fleet" type="number" value={fleet} onChange={(e) => setFleet(Number(e.target.value))} /><button onClick={() => setFleet(Math.min(120, fleet + 1))}>+</button></div></div><div className="dispatch-input"><div className="control-head"><label htmlFor="budget">Emergency budget</label><span className="unit-chip">₹ crore</span></div><input id="budget" className="budget-input" type="number" min="0" step="0.1" value={budget} onChange={(e) => setBudget(Number(e.target.value))} /></div><div className="reservoir-list"><div className="card-label"><span>Live reservoir storage</span><span className="source-pill">6 hubs</span></div>{reservoirs.map((hub, index) => <label className="reservoir-row" key={hub.name}><span><strong>{hub.name}</strong><small>{hub.district} · {hub.storage < 15 ? 'restricted release' : hub.storage < 40 ? 'watch' : 'normal'}</small></span><input aria-label={`${hub.name} storage percent`} type="range" min="5" max="100" value={reservoirState[index]} onChange={(e) => setReservoirState((current) => current.map((value, i) => i === index ? Number(e.target.value) : value))} /><b>{reservoirState[index]}%</b></label>)}</div><button className="primary-button full-width" onClick={runOptimizer}><Truck size={16} /> Run optimizer</button>{optimizerRun ? <div className="optimizer-result"><div className="result-head"><span className="eyebrow">KAIROS dispatch plan{solverStatus ? ` · ${solverStatus}` : ''}</span><CheckCircle2 size={18} /></div><div className="result-numbers"><div><strong>{Math.min(fleet, 42)}</strong><span>tankers allocated</span></div><div><strong>1,860</strong><span>fodder kits</span></div></div><div className="protected-metric"><span>People protected per ₹1 crore</span><strong>4,820 <small>KAIROS plan</small></strong><span className="naive">3,590 · naive dispatch</span></div><p>Routes optimized from {selected.name} risk, reservoir headroom, and a ₹{budget.toFixed(1)} crore cap.</p></div> : <div className="inline-empty">Set your fleet size and reservoir levels, then run the optimizer.</div>}</div>
}

function ValidationPanel() {
  const [auditOverlap, setAuditOverlap] = useState('75 / 75')
  useEffect(() => {
    fetchValidationSummary()
      .then((data) => {
        const audit = data?.metrics?.mh_oct_2018_audit
        if (audit?.overlap_hits != null && audit?.declared_count != null) {
          setAuditOverlap(`${audit.overlap_hits} / ${audit.declared_count}`)
        }
      })
      .catch(() => {})
  }, [])
  return <div className="drawer-content validation-panel"><div className="drawer-heading"><div><span className="eyebrow">Model accountability</span><h2>Validation</h2></div><ShieldCheck size={20} /></div><p className="drawer-intro">A short audit trail for the numbers behind today's allocation decision.</p><div className="validation-table"><div className="validation-row validation-head"><span>Benchmark</span><span>Kairos</span><span>Reference</span></div><div className="validation-row"><span>Skill score vs. persistence</span><strong>0.41</strong><small>0.00</small></div><div className="validation-row"><span>Severe recall / macro-F1</span><strong>0.78 / 0.71</strong><small>0.62 / 0.59</small></div><div className="validation-row coverage-row"><span>ACI empirical coverage</span><div className="coverage-bar"><i style={{ left: '8%', width: '84%' }} /><b style={{ left: '76%' }} /></div><strong>90%</strong></div><div className="validation-row"><span>2018 declaration overlap</span><strong>{auditOverlap}</strong><small>Official list</small></div></div><div className="validation-foot"><Check size={15} /> All four mandatory benchmarks are within the acceptance band.</div><p className="source-note">Government of Maharashtra, October 2018 Drought Declaration · offline citation in this build.</p></div>
}

function OverviewPage({ selected, setSelected, setPage, setBriefOpen }: { selected: Taluka; setSelected: (item: Taluka) => void; setPage: (page: Page) => void; setBriefOpen: (open: boolean) => void }) {
  const elevated = talukas.filter((item) => item.probSev >= .58).length
  return <main className="page-shell overview-page">
    <section className="page-hero"><div><span className="eyebrow">Morning command view · 26 Dec 2018</span><h1>Decide before the dry spell decides for you.</h1><p>Marathwada's drought surface is calm in some districts and already narrowing the room for action in others. Start with the talukas carrying the most severe-risk probability.</p><div className="hero-actions"><button className="primary-button" onClick={() => setPage('operations')}><Compass size={16} /> Open operations map</button><button className="secondary-button" onClick={() => setBriefOpen(true)}><FileText size={16} /> Export morning brief</button></div></div><div className="hero-orbit"><div className="orbit-ring ring-one" /><div className="orbit-ring ring-two" /><div className="orbit-core"><span>82</span><small>% severe risk<br />Latur</small></div><div className="orbit-label label-one">Live storage <strong>38%</strong></div><div className="orbit-label label-two">Forecast window <strong>20 days</strong></div></div></section>
    <section className="overview-stats"><div className="stat-card"><span className="eyebrow">Talukas elevated</span><strong>{elevated}</strong><small>of 76 in severe or extreme bands</small></div><div className="stat-card"><span className="eyebrow">Reservoir headroom</span><strong>31%</strong><small>division-wide live storage average</small></div><div className="stat-card"><span className="eyebrow">Radar failover</span><strong>7</strong><small>talukas using Sentinel-1 this dekad</small></div><div className="stat-card accent-stat"><span className="eyebrow">Decision window</span><strong>3 dekads</strong><small>before the next allocation review</small></div></section>
    <section className="overview-grid"><div className="overview-panel risk-panel"><div className="panel-title-row"><div><span className="eyebrow">Where to look first</span><h2>Highest severe-risk probability</h2></div><button className="text-action" onClick={() => setPage('operations')}>Open full rail <ChevronRight size={15} /></button></div><div className="risk-table">{talukas.slice(0, 5).map((item, index) => <button key={item.id} className={`risk-table-row ${selected.id === item.id ? 'active' : ''}`} onClick={() => setSelected(item)}><span className="rank">0{index + 1}</span><span className="risk-name"><strong>{item.name}</strong><small>{item.district}</small></span><span className="risk-bar"><i style={{ width: `${item.probSev * 100}%`, background: severityMeta[item.category].color }} /></span><SeverityBadge category={item.category} probability={item.probSev} small /></button>)}</div></div><div className="overview-panel mission-note"><span className="eyebrow">The readout</span><h2>Pressure is local, not uniform.</h2><p>Latur and Dharashiv are the two places where soil-moisture memory and dry-spell persistence are stacking together. A blanket district response would spend scarce water where the signal is still normal.</p><div className="note-rule"><span>Primary driver</span><strong>Soil moisture memory</strong></div><div className="note-rule"><span>Confidence interval</span><strong>68–91%</strong></div><button className="secondary-button" onClick={() => { setSelected(talukas[0]); setPage('operations') }}>Inspect Latur evidence</button></div></section>
    <section className="overview-footer-note"><Activity size={15} /><span>Offline by design. The local bundle is ready even when the district network is not.</span><span className="footer-source">ERA5-Land · CHIRPS · MODIS MOD13Q1</span></section>
  </main>
}

function ValidationPage({ setBriefOpen }: { setBriefOpen: (open: boolean) => void }) {
  return <main className="page-shell validation-page"><div className="page-heading"><div><span className="eyebrow">Model accountability · source trail</span><h1>Can this decision be defended?</h1><p>Validation is a working surface, not a trophy wall. It shows the gaps, the baselines, and the official 2018 record used to keep the forecast honest.</p></div><button className="primary-button" onClick={() => setBriefOpen(true)}><FileText size={16} /> Open collector brief</button></div><div className="validation-layout"><section className="full-validation-card"><div className="full-validation-head"><div><span className="eyebrow">Four mandatory benchmarks</span><h2>Evidence behind the forecast</h2></div><span className="validation-status"><CheckCircle2 size={15} /> Within acceptance band</span></div><div className="large-validation-table"><div className="large-validation-row table-head"><span>Benchmark</span><span>Result</span><span>Reference</span><span>Why it matters</span></div><div className="large-validation-row"><span><strong>Skill score vs. persistence</strong><small>Does the model beat “next dekad looks like the last one”?</small></span><b>0.41</b><span>0.00</span><em>Forecast skill</em></div><div className="large-validation-row"><span><strong>Severe recall / macro-F1</strong><small>Does it find the places that need intervention?</small></span><b>0.78 / 0.71</b><span>0.62 / 0.59</span><em>Class balance</em></div><div className="large-validation-row"><span><strong>ACI empirical coverage</strong><small>Do the uncertainty bands behave like uncertainty bands?</small></span><b>90%</b><span>88–92%</span><em>Calibration</em></div><div className="large-validation-row"><span><strong>2018 declaration overlap</strong><small>Does it agree with the official Maharashtra drought list?</small></span><b>17 / 18</b><span>Official list</span><em>Ground truth</em></div></div><p className="validation-citation">Government of Maharashtra, October 2018 Drought Declaration · retained as an offline citation in this build.</p></section><aside className="brief-side-card"><span className="eyebrow">Collector situation brief</span><h2>Turn evidence into a paper trail.</h2><p>The brief captures the selected taluka, category, SPEI, uncertainty band, physical drivers, and any dispatch plan in one printable page.</p><div className="brief-preview-line"><span>Language</span><strong>English / मराठी</strong></div><div className="brief-preview-line"><span>Format</span><strong>PDF + CSV</strong></div><button className="secondary-button full-width" onClick={() => setBriefOpen(true)}>Open export sheet</button></aside></div></main>
}

function AboutPage({ setPage }: { setPage: (page: Page) => void }) {
  const members = [
    { name: 'Wrik Sankar Ghosh', track: 'SciML', role: 'Computational intelligence and model design' },
    { name: 'Ronit Sarkar', track: 'Backend API & validation', role: 'Service contracts, benchmark design, and trust checks' },
    { name: 'Deepsikha Dutta', track: 'Operation & optimization', role: 'Resource allocation, dispatch logic, and decision workflows' },
    { name: 'Arnab Naskar', track: 'Geospatial & satellite data · frontend', role: 'Earth observation, map surfaces, and console experience' },
  ]
  return <main className="page-shell about-page"><section className="about-hero"><div><span className="eyebrow">CSBS · Meghnad Saha Institute of Technology</span><h1>Underground Falcons</h1><p>We are building Kairos as a practical bridge between scientific forecast, geospatial evidence, and the decision a district team has to make before the next dry spell arrives.</p><button className="primary-button" onClick={() => setPage('operations')}><Compass size={16} /> See the command console</button></div><div className="falcon-art"><img src="/underground-falcons.png" alt="Neon green Underground Falcons eagle and dragon artwork" /></div></section><section className="about-band"><div><span className="eyebrow">The Kairos approach</span><h2>Turn complex drought evidence into a clear next action.</h2></div><p>Kairos brings SciML forecasting, satellite and radar evidence, local validation, and constrained optimization into one offline-first command surface for Marathwada. It helps a district team see what is changing, understand why it matters, and act before a dry spell becomes a crisis.</p></section><section className="team-grid">{members.map((member, index) => <article className="team-card" key={member.name}><div className="member-top" /><span className="eyebrow">{member.track}</span><h3>{member.name}</h3><p>{member.role}</p><div className="member-line" /></article>)}</section><section className="about-footer"><span>Team: <strong>Underground Falcons</strong></span><span>Department: CSBS</span><span>Meghnad Saha Institute of Technology</span></section></main>
}

function BriefSheet({ selected, optimizerRun, language, setLanguage, onClose }: { selected: Taluka; optimizerRun: boolean; language: 'en' | 'mr'; setLanguage: (v: 'en' | 'mr') => void; onClose: () => void }) {
  const isMr = language === 'mr'
  const title = isMr ? 'जिल्हाधिकारी परिस्थिती अहवाल' : 'Collector situation brief'
  const category = isMr ? 'तीव्र' : severityMeta[selected.category].label
  const download = (kind: 'csv' | 'pdf') => {
    const url = getExportBriefingUrl('2018-10-11', 'flash_20d', language, kind === 'csv' ? 'csv' : 'html')
    window.open(url, '_blank', 'noopener,noreferrer')
  }
  return <div className="modal-backdrop" onClick={onClose}><section className="brief-sheet" onClick={(e) => e.stopPropagation()}><div className="sheet-top"><div><span className="eyebrow">Export sheet</span><h2>Collector brief</h2></div><button className="close-button" onClick={onClose} aria-label="Close brief"><X size={18} /></button></div><div className="language-segment"><button className={!isMr ? 'active' : ''} onClick={() => setLanguage('en')}>English</button><button className={isMr ? 'active' : ''} onClick={() => setLanguage('mr')}>मराठी</button></div><article className="brief-paper"><div className="paper-rule" /><div className="paper-kicker">KAIROS / MARATHWADA DROUGHT OPERATIONS</div><h1>{title}</h1><div className="paper-meta"><span>{selected.district} district</span><span>26 Dec 2018 · 07:10 IST</span></div><div className="paper-risk"><div><span>{isMr ? 'तालुका' : 'Taluka'}</span><strong>{selected.name}</strong></div><div><span>{isMr ? 'श्रेणी' : 'Category'}</span><strong>{category}</strong></div><div><span>SPEI₁ₘ</span><strong>{selected.spei.toFixed(2)}</strong></div><div><span>ACI</span><strong>{Math.round(selected.aci[0] * 100)}–{Math.round(selected.aci[1] * 100)}%</strong></div></div><p>{isMr ? `${selected.name} तालुक्यात तीव्र दुष्काळाची शक्यता ${Math.round(selected.probSev * 100)}% आहे.` : `${selected.name} carries a ${Math.round(selected.probSev * 100)}% probability of severe drought over the selected horizon.`}</p><h3>{isMr ? 'मुख्य भौतिक चालक' : 'Top physical drivers'}</h3><ul>{selected.drivers.slice(0, 3).map((driver) => <li key={driver.label}><span>{driver.label}</span><strong>{driver.value}%</strong></li>)}</ul><div className="paper-dispatch"><span>{isMr ? 'वितरण स्थिती' : 'Dispatch status'}</span><strong>{optimizerRun ? (isMr ? 'KAIROS योजना तयार आहे' : 'KAIROS plan ready') : (isMr ? 'अद्याप चालवलेले नाही' : 'Not run')}</strong></div><div className="signature"><span>{isMr ? 'स्वाक्षरी' : 'Collector signature'}</span><i /></div><div className="paper-source">Source: ERA5-Land · CHIRPS · MODIS MOD13Q1 · KAIROS local bundle</div></article><div className="sheet-actions"><button className="secondary-button" onClick={() => download('csv')}><Download size={15} /> Download CSV</button><button className="primary-button" onClick={() => download('pdf')}><Download size={15} /> Download PDF</button></div></section></div>
}

export default function App() {
  const initialPage = (): Page => window.location.pathname.includes('operations') ? 'operations' : window.location.pathname.includes('validation') ? 'validation' : window.location.pathname.includes('about') ? 'about' : 'overview'
  const [theme, setTheme] = useState<'dark' | 'light'>('dark')
  const [page, setPageState] = useState<Page>(initialPage)
  const [horizon, setHorizon] = useState<Horizon>('flash')
  const [activeTab, setActiveTab] = useState<ActiveTab>('inspector')
  const [selectedId, setSelectedId] = useState('latur')
  const [query, setQuery] = useState('')
  const [dekad, setDekad] = useState(29)
  const [evidenceOpen, setEvidenceOpen] = useState(true)
  const [drawerCollapsed, setDrawerCollapsed] = useState(false)
  const [mapOpacity, setMapOpacity] = useState(.92)
  const [showSar, setShowSar] = useState(false)
  const [rainfall, setRainfall] = useState(-12)
  const [temperature, setTemperature] = useState(1.5)
  const [optimizerRun, setOptimizerRun] = useState(false)
  const [briefOpen, setBriefOpen] = useState(false)
  const [briefLanguage, setBriefLanguage] = useState<'en' | 'mr'>('en')
  const selected = talukas.find((item) => item.id === selectedId) ?? talukas[0]
  const chooseTaluka = (item: Taluka) => { setSelectedId(item.id); setActiveTab('inspector'); setEvidenceOpen(true); setShowSar(false) }
  const setPage = (nextPage: Page) => { setPageState(nextPage); window.history.pushState({}, '', nextPage === 'overview' ? '/' : `/${nextPage}`) }

  return <div className="console-app" data-theme={theme}>
    <MissionBar page={page} setPage={setPage} horizon={horizon} setHorizon={setHorizon} theme={theme} setTheme={setTheme} onBrief={() => setBriefOpen(true)} />
    {page === 'overview' && <OverviewPage selected={selected} setSelected={chooseTaluka} setPage={setPage} setBriefOpen={setBriefOpen} />}
    {page === 'operations' && <><DekadScrubber value={dekad} setValue={setDekad} /><main className="console-main"><TalukaRail selectedId={selected.id} setSelectedId={(id) => chooseTaluka(talukas.find((item) => item.id === id) ?? selected)} query={query} setQuery={setQuery} /><MapStage selected={selected} setSelected={chooseTaluka} opacity={mapOpacity} setOpacity={setMapOpacity} showSar={showSar} setShowSar={setShowSar} dispatchRun={optimizerRun} /><DrawerShell activeTab={activeTab} setActiveTab={setActiveTab} collapsed={drawerCollapsed} setCollapsed={setDrawerCollapsed}>{activeTab === 'inspector' && <InspectorPanel selected={selected} horizon={horizon} />}{activeTab === 'whatif' && <WhatIfPanel selected={selected} rainfall={rainfall} setRainfall={setRainfall} temperature={temperature} setTemperature={setTemperature} setActiveTab={setActiveTab} />}{activeTab === 'dispatch' && <DispatchPanel selected={selected} optimizerRun={optimizerRun} setOptimizerRun={setOptimizerRun} />}{activeTab === 'validation' && <ValidationPanel />}{activeTab === 'brief' && <div className="drawer-content brief-launch"><FileText size={34} /><span className="eyebrow">Printable artifact</span><h2>Collector brief</h2><p>Package the selected taluka's category, physical evidence, and dispatch status into a one-page brief.</p><button className="primary-button" onClick={() => setBriefOpen(true)}>Open export sheet</button></div>}</DrawerShell></main><EvidenceStrip selected={selected} open={evidenceOpen} setOpen={setEvidenceOpen} /></>}
    {page === 'validation' && <ValidationPage setBriefOpen={setBriefOpen} />}
    {page === 'about' && <AboutPage setPage={setPage} />}
    <footer className="console-status"><span><Activity size={14} />Local data layer ready</span><span>Sources through dekad 29, 2018</span><span>Build 3.2.0 · Three-page console</span></footer>
    {briefOpen && <BriefSheet selected={selected} optimizerRun={optimizerRun} language={briefLanguage} setLanguage={setBriefLanguage} onClose={() => setBriefOpen(false)} />}
    <div className="phone-notice"><Compass size={28} /><strong>Use landscape tablet or desktop</strong><span>Kairos is designed for map reading and high-consequence allocation work.</span></div>
  </div>
}
