import Papa from 'papaparse'

export const POLICY800_BASE = '/policy800'

export async function fetchJson(relPath) {
  const path = `${POLICY800_BASE}/${relPath}`.replaceAll('//', '/')
  const r = await fetch(path)
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}: ${path}`)
  return await r.json()
}

export async function fetchCsv(relPath) {
  const path = `${POLICY800_BASE}/${relPath}`.replaceAll('//', '/')
  const r = await fetch(path)
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}: ${path}`)
  const text = await r.text()
  const parsed = Papa.parse(text, { header: true, dynamicTyping: true, skipEmptyLines: true })
  if (parsed.errors?.length) throw new Error(`CSV parse error: ${parsed.errors[0]?.message || 'unknown'}`)
  return parsed.data
}

export function asNumber(x) {
  const n = typeof x === 'number' ? x : Number(x)
  return Number.isFinite(n) ? n : null
}

export function guessXYKeys(rows) {
  const row = rows?.[0]
  if (!row) return { x: null, y: null }
  const keys = Object.keys(row)
  const prefer = (cands) => cands.find((k) => keys.includes(k)) || null
  return {
    x: prefer(['x', 'x1', 'pc1', 'pca1', 'tsne_x', 'umap_x', 'dim1']),
    y: prefer(['y', 'x2', 'pc2', 'pca2', 'tsne_y', 'umap_y', 'dim2']),
  }
}

