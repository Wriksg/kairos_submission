export type SeverityCategory = 'normal' | 'watch' | 'moderate' | 'severe' | 'extreme'

export const severityMeta: Record<SeverityCategory, { label: string; color: string; tint: string; pattern: string; threshold: string }> = {
  normal: { label: 'Normal', color: '#3A9D9A', tint: '#A8E0D5', pattern: 'solid', threshold: 'SPEI above −0.5' },
  watch: { label: 'Watch', color: '#A8A449', tint: '#D9D58E', pattern: 'watch-hatch', threshold: 'SPEI −1.0 to −0.5' },
  moderate: { label: 'Moderate', color: '#D59A3A', tint: '#F0D09A', pattern: 'moderate-hatch', threshold: 'SPEI −1.5 to −1.0' },
  severe: { label: 'Severe', color: '#D05A3A', tint: '#F0B09D', pattern: 'severe-hatch', threshold: 'SPEI −2.0 to −1.5' },
  extreme: { label: 'Extreme', color: '#772A2F', tint: '#F0B09D', pattern: 'extreme-hatch', threshold: 'SPEI below −2.0' },
}

export const categoryFromProbability = (value: number): SeverityCategory => {
  if (value >= 0.78) return 'extreme'
  if (value >= 0.58) return 'severe'
  if (value >= 0.38) return 'moderate'
  if (value >= 0.18) return 'watch'
  return 'normal'
}
