import Papa from 'papaparse'

export const ANALYSIS_BASE = '/analysis/policy800_cluster_eval_copy'

export async function fetchAnalysisJson(relPath) {
  const path = `${ANALYSIS_BASE}/${relPath}`.replaceAll('//', '/')
  const r = await fetch(path)
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}: ${path}`)
  return await r.json()
}

export async function fetchAnalysisText(relPath) {
  const path = `${ANALYSIS_BASE}/${relPath}`.replaceAll('//', '/')
  const r = await fetch(path)
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}: ${path}`)
  return await r.text()
}

export async function fetchAnalysisCsv(relPath) {
  const path = `${ANALYSIS_BASE}/${relPath}`.replaceAll('//', '/')
  const r = await fetch(path)
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}: ${path}`)
  const text = await r.text()
  const parsed = Papa.parse(text, { header: true, dynamicTyping: true, skipEmptyLines: true })
  if (parsed.errors?.length) throw new Error(`CSV parse error: ${parsed.errors[0]?.message || 'unknown'}`)
  return parsed.data
}

