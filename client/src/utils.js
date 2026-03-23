export function fmtNum(n) {
  if (n >= 1_000_000) return (n / 1_000_000).toFixed(1) + 'M'
  if (n >= 1_000) return (n / 1_000).toFixed(1) + 'K'
  return String(n)
}

export function num(n) {
  return Number(n).toLocaleString('vi-VN')
}

export async function fetchJson(url, options) {
  const r = await fetch(url, options)
  const text = await r.text()
  if (!text || !text.trim()) return { error: `Server trả về rỗng (HTTP ${r.status})` }
  try {
    const json = JSON.parse(text)
    if (!r.ok && !json.error)
      return { error: `HTTP ${r.status}: ${json.message || json.error || text.slice(0, 120)}` }
    return json
  } catch {
    return { error: `Phản hồi không phải JSON (HTTP ${r.status}): ${text.slice(0, 120)}` }
  }
}

export function timeNow() {
  return new Date().toLocaleTimeString('vi-VN')
}

export function sentLabel(s) {
  return s === 'positive' ? '😊 Tích cực' : s === 'negative' ? '😞 Tiêu cực' : '😐 Trung lập'
}

export function sentIcon(s) {
  return s === 'positive' ? '😊' : s === 'negative' ? '😞' : '😐'
}
