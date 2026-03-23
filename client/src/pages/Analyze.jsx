import { Link } from 'react-router-dom'

export default function Analyze() {
  return (
    <div className="legacy-root analyze-page">
      <div className="topnav">
        <span className="logo">🔬</span>
        <h1>Phân tích Video</h1>
        <span className="badge">React Route</span>
        <Link className="nav-link" to="/">← Về dashboard</Link>
      </div>

      <div style={{ flex: 1, overflow: 'hidden', borderTop: '1px solid var(--border)' }}>
        <iframe
          title="Analyze Legacy"
          src="/analyze.html"
          style={{ width: '100%', height: '100%', border: 'none', background: 'var(--bg)' }}
        />
      </div>
    </div>
  )
}
