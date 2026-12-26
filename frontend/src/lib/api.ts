export type ApiHorizon = 'flash_20d' | 'seasonal_1m' | 'seasonal_3m'

export function mapHorizon(h: 'flash' | 'month' | 'quarter'): ApiHorizon {
  if (h === 'month') return 'seasonal_1m'
  if (h === 'quarter') return 'seasonal_3m'
  return 'flash_20d'
}

export async function fetchHealth() {
  const res = await fetch('/api/v1/health')
  if (!res.ok) throw new Error(`health failed: ${res.status}`)
  return res.json()
}

export async function fetchMapState(date: string, horizon: ApiHorizon) {
  const res = await fetch(`/api/v1/map-state?date=${encodeURIComponent(date)}&horizon=${horizon}`)
  if (!res.ok) throw new Error(`map-state failed: ${res.status}`)
  return res.json()
}

export async function fetchTalukaExplain(talukaId: string, date: string, horizon: ApiHorizon) {
  const res = await fetch(
    `/api/v1/taluka/${encodeURIComponent(talukaId)}/explain?date=${encodeURIComponent(date)}&horizon=${horizon}`,
  )
  if (!res.ok) throw new Error(`explain failed: ${res.status}`)
  return res.json()
}

export async function postSimulateWhatIf(payload: {
  date: string
  horizon: ApiHorizon
  rain_delta_pct: number
  temp_delta_c: number
}) {
  const res = await fetch('/api/v1/simulate-what-if', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!res.ok) throw new Error(`simulate-what-if failed: ${res.status}`)
  return res.json()
}

export async function postOptimizeDispatch(payload: {
  date: string
  horizon: ApiHorizon
  n_tankers: number
  budget_lakhs: number
  reservoir_storage_pct: Record<string, number>
}) {
  const res = await fetch('/api/v1/optimize-dispatch', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!res.ok) throw new Error(`optimize-dispatch failed: ${res.status}`)
  return res.json()
}

export async function fetchValidationSummary() {
  const res = await fetch('/api/v1/validation-summary')
  if (!res.ok) throw new Error(`validation-summary failed: ${res.status}`)
  return res.json()
}

export function getExportBriefingUrl(
  date: string,
  horizon: ApiHorizon,
  lang: 'en' | 'mr',
  fmt: 'csv' | 'html',
) {
  return `/api/v1/export-briefing?date=${encodeURIComponent(date)}&horizon=${horizon}&lang=${lang}&fmt=${fmt}`
}
