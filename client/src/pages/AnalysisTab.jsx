import { useEffect, useMemo, useState } from 'react'
import {
  BarChart3, Bot, Eye, Heart, MessageCircle, Search,
  PlayCircle, RefreshCw, Trash2, AlertCircle, Loader2,
  ThumbsUp, ThumbsDown, Minus, Target, Zap, ChevronDown,
} from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle, CardDescription, CardAction } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Progress } from '@/components/ui/progress'
import { Input } from '@/components/ui/input'
import { Tabs, TabsList, TabsTrigger, TabsContent } from '@/components/ui/tabs'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription } from '@/components/ui/dialog'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Separator } from '@/components/ui/separator'
import { cn } from '@/lib/utils'

/* ── helpers ─────────────────────────────────────────── */

function num(n) {
  return Number(n || 0).toLocaleString('vi-VN')
}

function normalizeVideoAnalysisPayload(payload) {
  const overview = payload?.overview || {}
  const total = Number(overview?.total || 0)
  const comments = Array.isArray(payload?.comments) ? payload.comments : []

  const sanitizeComment = (c) => ({
    ...c,
    label: String(c?.label || '').toLowerCase(),
    score: Number(c?.score || 0),
    confidence: Number(c?.confidence || 0),
    likes: Number(c?.likes || 0),
  })

  const normalizedComments = comments.map(sanitizeComment)

  const buildTopByLabel = (label, fallbackSorter) => {
    const source = Array.isArray(fallbackSorter)
      ? fallbackSorter
      : normalizedComments.filter((c) => c.label === label)
    return source
      .map(sanitizeComment)
      .filter((c) => c.label === label)
      .sort((a, b) => Number(b.score || 0) - Number(a.score || 0))
      .slice(0, 15)
  }

  const distribution = Array.isArray(payload?.distribution)
    ? payload.distribution.map((d) => {
      const percentage = Number(d?.percentage || 0)
      const count = d?.count != null ? Number(d.count) : Math.round((percentage / 100) * total)
      return { ...d, percentage, count }
    })
    : []

  return {
    ...payload,
    overview: {
      total,
      positive: Number(overview?.positive || 0),
      negative: Number(overview?.negative || 0),
      neutral: Number(overview?.neutral || 0),
      avgScore: Number(overview?.avgScore || 0),
      avgConfidence: Number(overview?.avgConfidence || 0),
      filtered: Number(overview?.filtered || 0),
      totalInput: Number(overview?.totalInput || total),
      sentimentRatio: overview?.sentimentRatio != null
        ? Number(overview.sentimentRatio)
        : total ? Number(((Number(overview?.positive || 0) / total) * 100).toFixed(1)) : 0,
    },
    distribution,
    comments: normalizedComments,
    topPositive: buildTopByLabel('positive', payload?.topPositive),
    topNegative: buildTopByLabel('negative', payload?.topNegative),
  }
}

/* ── small reusable pieces ───────────────────────────── */

function StatCard({ icon: Icon, label, value, color, raw }) {
  return (
    <div className="flex flex-col items-center gap-1 rounded-lg border border-border/60 bg-secondary/30 px-3 py-3 text-center transition-colors hover:bg-secondary/50">
      <span className={cn('text-xl font-extrabold tracking-tight', color)}>
        {raw ? Number(value).toFixed(3) : num(value)}
      </span>
      <span className="flex items-center gap-1 text-[11px] text-muted-foreground">
        {Icon && <Icon className="size-3" />} {label}
      </span>
    </div>
  )
}

function ScoreDisplay({ score }) {
  const cls = score > 0.05 ? 'text-emerald-400' : score < -0.05 ? 'text-red-400' : 'text-zinc-400'
  return (
    <span className={cn('font-bold tabular-nums', cls)}>
      {score > 0 ? '+' : ''}{score.toFixed(3)}
    </span>
  )
}

function DistributionBar({ label, pct, color }) {
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-xs">
        <span>{label}</span>
        <span className="font-semibold">{pct}%</span>
      </div>
      <div className="h-1.5 rounded-full bg-secondary overflow-hidden">
        <div className="h-full rounded-full transition-all duration-500" style={{ width: `${pct}%`, background: color }} />
      </div>
    </div>
  )
}

/* ── Main Component ──────────────────────────────────── */

export default function AnalysisTab({ videos, openComments }) {
  const [svmData, setSvmData] = useState(null)
  const [svmLoading, setSvmLoading] = useState(false)
  const [svmError, setSvmError] = useState('')
  const [svmSearch, setSvmSearch] = useState('')
  const [topMetric, setTopMetric] = useState('views')
  const [topVideos, setTopVideos] = useState([])
  const [topVideosLoading, setTopVideosLoading] = useState(false)
  const [keywords, setKeywords] = useState([])
  const [topCommenters, setTopCommenters] = useState([])
  const [topLikedComments, setTopLikedComments] = useState([])
  const [svmDetail, setSvmDetail] = useState({
    open: false, loading: false, error: '', tab: 'all', videoId: '', data: null,
  })
  const [geminiData, setGeminiData] = useState(null)
  const [geminiLoading, setGeminiLoading] = useState(false)
  const [geminiError, setGeminiError] = useState('')
  const [geminiProgress, setGeminiProgress] = useState({ label: '', pct: 0 })
  const [geminiDialog, setGeminiDialog] = useState({ open: false, videoId: '' })

  /* ── API calls ─────────────────────────────────────── */

  const loadSvmAnalysis = async () => {
    setSvmLoading(true)
    setSvmError('')
    try {
      const [sentimentRes, keywordsRes, commentersRes, likedRes, topRes] = await Promise.all([
        fetch('/analysis/sentiment-python?engine=svm'),
        fetch('/analysis/comments/keywords?limit=20'),
        fetch('/analysis/top-commenters?limit=15'),
        fetch('/analysis/comments/top-liked?limit=15'),
        fetch(`/analysis/top-videos?metric=${topMetric}&limit=10`),
      ])
      const data = await sentimentRes.json()
      const keywordsData = await keywordsRes.json()
      const commentersData = await commentersRes.json()
      const likedData = await likedRes.json()
      const topData = await topRes.json()
      if (!sentimentRes.ok || data?.error) throw new Error(data?.error || 'Không tải được phân tích SVM')
      setSvmData(data)
      setKeywords(keywordsData?.topWords || [])
      setTopCommenters(commentersData?.data || [])
      setTopLikedComments(likedData?.data || [])
      setTopVideos(topData?.data || [])
    } catch (err) {
      setSvmError(err.message)
    } finally {
      setSvmLoading(false)
    }
  }

  const loadGeminiCache = async () => {
    try {
      const res = await fetch('/analysis/sentiment-ai')
      const data = await res.json()
      if (data?.cached) setGeminiData(data)
    } catch { }
  }

  const runGeminiAnalysis = async (videoIds) => {
    setGeminiLoading(true)
    setGeminiError('')
    setGeminiProgress({ label: 'Khởi tạo...', pct: 0 })
    setGeminiDialog({ open: true, videoId: videoIds || '' })
    try {
      const body = videoIds ? JSON.stringify({ videoIds: Array.isArray(videoIds) ? videoIds : [videoIds] }) : undefined
      const res = await fetch('/analysis/sentiment-ai/run', {
        method: 'POST',
        headers: body ? { 'Content-Type': 'application/json' } : {},
        body,
      })
      if (!res.ok) throw new Error('Lỗi kết nối API Gemini')
      const reader = res.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      while (true) {
        const { value, done } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop() || ''
        for (const line of lines) {
          if (!line.startsWith('data: ')) continue
          try {
            const d = JSON.parse(line.slice(6))
            if (d.type === 'progress') setGeminiProgress({ label: d.msg || '', pct: d.pct || 0 })
            else if (d.type === 'done') { setGeminiData(d.result || d); setGeminiLoading(false) }
            else if (d.type === 'error') { setGeminiError(d.msg || 'Lỗi không xác định'); setGeminiLoading(false) }
            else if (d.type === 'warn') setGeminiProgress((p) => ({ ...p, label: d.msg || p.label }))
          } catch { }
        }
      }
    } catch (err) {
      setGeminiError(err.message || 'Lỗi Gemini')
    } finally {
      setGeminiLoading(false)
    }
  }

  const clearGeminiCache = async () => {
    try {
      await fetch('/analysis/sentiment-ai/cache', { method: 'DELETE' })
      setGeminiData(null)
      setGeminiError('')
    } catch { }
  }

  const loadTopVideos = async (metric) => {
    setTopVideosLoading(true)
    try {
      const res = await fetch(`/analysis/top-videos?metric=${metric}&limit=10`)
      const data = await res.json()
      if (!res.ok || data?.error) throw new Error(data?.error || 'Không tải được top video')
      setTopVideos(data?.data || [])
    } catch { setTopVideos([]) }
    finally { setTopVideosLoading(false) }
  }

  const openSvmDetail = async (videoId) => {
    if (!videoId) return
    setSvmDetail({ open: true, loading: true, error: '', tab: 'all', videoId, data: null })
    try {
      const res = await fetch(`/analysis/sentiment-python/video/${videoId}?engine=svm`)
      const data = await res.json()
      if (!res.ok || data?.error) throw new Error(data?.error || 'Không tải được chi tiết video')
      setSvmDetail((prev) => ({ ...prev, loading: false, data: normalizeVideoAnalysisPayload(data) }))
    } catch (err) {
      setSvmDetail((prev) => ({ ...prev, loading: false, error: err.message }))
    }
  }

  const closeSvmDetail = () => {
    setSvmDetail({ open: false, loading: false, error: '', tab: 'all', videoId: '', data: null })
  }

  /* ── Computed ───────────────────────────────────────── */

  const svmRows = useMemo(() => {
    const rows = svmData?.byVideo || []
    const q = svmSearch.trim().toLowerCase()
    if (!q) return rows
    return rows.filter((v) => {
      const desc = String(v?.desc || '').toLowerCase()
      const id = String(v?.videoId || '').toLowerCase()
      return desc.includes(q) || id.includes(q)
    })
  }, [svmData?.byVideo, svmSearch])

  const svmOverview = useMemo(() => {
    const o = svmData?.overview
    if (!o) return null
    return o
  }, [svmData?.overview])

  const svmPercent = useMemo(() => {
    const o = svmData?.overview
    const total = Number(o?.total || 0)
    if (!total) return { pos: 0, neg: 0, neu: 0 }
    return {
      pos: Number(((Number(o?.positive || 0) / total) * 100).toFixed(1)),
      neg: Number(((Number(o?.negative || 0) / total) * 100).toFixed(1)),
      neu: Number(((Number(o?.neutral || 0) / total) * 100).toFixed(1)),
    }
  }, [svmData?.overview])

  /* ── Effects ────────────────────────────────────────── */

  useEffect(() => { loadGeminiCache() }, [])
  useEffect(() => { if (svmData) loadTopVideos(topMetric) }, [svmData, topMetric])

  /* ── Render ─────────────────────────────────────────── */

  return (
    <div className="flex flex-col gap-4">
      {/* ══════════════════════════════════════════════════
          1. VIDEO LIST CARD
         ══════════════════════════════════════════════════ */}
      <Card>
        <CardHeader className="border-b border-border/50">
          <CardTitle className="flex items-center gap-2 text-sm">
            <BarChart3 className="size-4 text-cyan-600 dark:text-cyan-400" />
            Danh sách Video — Chọn để phân tích
          </CardTitle>
          <CardAction>
            <Button
              size="sm"
              variant="secondary"
              disabled={svmLoading}
              onClick={loadSvmAnalysis}
              className="gap-1.5"
            >
              {svmLoading ? <Loader2 className="size-3.5 animate-spin" /> : <PlayCircle className="size-3.5" />}
              {svmLoading ? 'Đang phân tích...' : 'Phân tích tất cả (PhoBERT + SVM)'}
            </Button>
          </CardAction>
        </CardHeader>
        <CardContent>
          {!videos.length ? (
            <div className="flex flex-col items-center gap-3 py-10 text-muted-foreground">
              <BarChart3 className="size-10 opacity-30" />
              <p className="text-sm">Chưa có dữ liệu video. Nhấn <strong>Bắt đầu Crawl</strong> để lấy.</p>
            </div>
          ) : (
            <div className="max-h-[480px] overflow-auto rounded-md border">
              <Table>
                <TableHeader className="bg-zinc-100 dark:bg-zinc-800/50">
                  <TableRow>
                    <TableHead className="w-10">#</TableHead>
                    <TableHead>Mô tả</TableHead>
                    <TableHead className="text-right"><Eye className="inline size-3 mr-1" />Xem</TableHead>
                    <TableHead className="text-right"><MessageCircle className="inline size-3 mr-1" />Cmt</TableHead>
                    <TableHead className="text-right"><Heart className="inline size-3 mr-1" />Thích</TableHead>
                    <TableHead className="text-center">Phân tích</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {videos.map((v, idx) => (
                    <TableRow key={v.videoId || idx}>
                      <TableCell className="text-muted-foreground text-xs">{idx + 1}</TableCell>
                      <TableCell className="max-w-[280px]">
                        <span className="block truncate text-xs" title={v?.desc || ''}>
                          {v?.desc || v?.videoId || '—'}
                        </span>
                      </TableCell>
                      <TableCell className="text-right tabular-nums text-xs">{num(v?.views || 0)}</TableCell>
                      <TableCell className="text-right tabular-nums text-xs">{num(v?.comments || 0)}</TableCell>
                      <TableCell className="text-right tabular-nums text-xs">{num(v?.likes || 0)}</TableCell>
                      <TableCell>
                        <div className="flex items-center justify-center gap-1">
                          <Button variant="ghost" size="icon" className="size-7" onClick={() => openSvmDetail(v?.videoId)} title="PhoBERT + SVM">
                            <BarChart3 className="size-3.5 text-cyan-600 dark:text-cyan-400" />
                          </Button>
                          <Button variant="ghost" size="icon" className="size-7" onClick={() => runGeminiAnalysis(v?.videoId)} title="Gemini AI" disabled={geminiLoading}>
                            <Bot className="size-3.5 text-purple-600 dark:text-purple-400" />
                          </Button>
                          <Button variant="ghost" size="icon" className="size-7" onClick={() => openComments(v)} title="Xem bình luận">
                            <MessageCircle className="size-3.5 text-zinc-400" />
                          </Button>
                        </div>
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
          )}
        </CardContent>
      </Card>

      {/* ══════════════════════════════════════════════════
          2. SVM ERROR
         ══════════════════════════════════════════════════ */}
      {!!svmError && (
        <Alert variant="destructive">
          <AlertCircle className="size-4" />
          <AlertDescription>{svmError}</AlertDescription>
        </Alert>
      )}

      {/* ══════════════════════════════════════════════════
          3. SVM RESULTS
         ══════════════════════════════════════════════════ */}
      {!svmError && !!svmData && (
        <Card>
          <CardHeader className="border-b border-border/50">
            <div>
              <CardTitle className="flex items-center gap-2 text-sm">
                <BarChart3 className="size-4 text-cyan-600 dark:text-cyan-400" />
                Kết quả phân tích SVM (tất cả video)
              </CardTitle>
              <CardDescription className="mt-1">
                <Badge variant="outline" className="gap-1 text-cyan-400 border-cyan-400/30">
                  <Zap className="size-3" />
                  {svmData?.engineLabel || 'SVM'}
                </Badge>
                <span className="ml-2 text-xs text-muted-foreground">
                  {svmData?.engine === 'PhoBERT' ? 'PhoBERT + SVM Dual Ensemble' : 'TF-IDF + LinearSVC'}
                </span>
              </CardDescription>
            </div>
            <CardAction>
              <Button size="sm" variant="outline" disabled={svmLoading} onClick={loadSvmAnalysis} className="gap-1.5">
                <RefreshCw className={cn('size-3', svmLoading && 'animate-spin')} /> Phân tích lại
              </Button>
            </CardAction>
          </CardHeader>

          <CardContent className="space-y-5">
            {/* Overview stats */}
            {svmOverview && (
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
                <StatCard icon={MessageCircle} label="Tổng bình luận" value={svmOverview.total} color="text-cyan-400" />
                <StatCard icon={ThumbsUp} label="Tích cực" value={svmOverview.positive} color="text-emerald-400" />
                <StatCard icon={ThumbsDown} label="Tiêu cực" value={svmOverview.negative} color="text-red-400" />
                <StatCard icon={Minus} label="Trung lập" value={svmOverview.neutral} color="text-zinc-400" />
                <StatCard icon={Target} label="Điểm TB" value={svmOverview.avgScore} color="text-amber-400" raw />
              </div>
            )}

            {/* Score + Distribution */}
            <div className="grid gap-3 sm:grid-cols-[160px_1fr]">
              <div className="flex flex-col items-center justify-center rounded-lg border bg-secondary/20 p-4">
                <div className={cn(
                  'flex size-14 items-center justify-center rounded-full border-[3px] text-base font-extrabold',
                  Number(svmData?.overview?.avgScore || 0) > 0.05
                    ? 'border-emerald-400 text-emerald-400'
                    : Number(svmData?.overview?.avgScore || 0) < -0.05
                      ? 'border-red-400 text-red-400'
                      : 'border-zinc-500 text-zinc-400'
                )}>
                  {Number(svmData?.overview?.avgScore || 0).toFixed(2)}
                </div>
                <span className="mt-2 text-[10px] text-muted-foreground">Điểm cảm xúc TB</span>
              </div>
              <div className="space-y-2 rounded-lg border bg-secondary/20 p-4">
                <DistributionBar label="😊 Tích cực" pct={svmPercent.pos} color="#0bda50" />
                <DistributionBar label="😐 Trung lập" pct={svmPercent.neu} color="#777" />
                <DistributionBar label="😔 Tiêu cực" pct={svmPercent.neg} color="#ff4444" />
              </div>
            </div>

            <Separator />

            {/* SVM video table */}
            <div>
              <div className="mb-3 flex items-center justify-between gap-3">
                <div className="relative flex-1 max-w-[280px]">
                  <Search className="absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground" />
                  <Input
                    placeholder="Tìm video..."
                    value={svmSearch}
                    onChange={(e) => setSvmSearch(e.target.value)}
                    className="pl-8 h-8 text-xs"
                  />
                </div>
                <span className="text-xs text-muted-foreground">
                  {svmRows.length} / {(svmData?.byVideo || []).length} video
                </span>
              </div>

              <div className="max-h-[380px] overflow-auto rounded-md border">
                <Table>
                  <TableHeader className="bg-zinc-100 dark:bg-zinc-800/50">
                    <TableRow>
                      <TableHead className="w-8">#</TableHead>
                      <TableHead>Video</TableHead>
                      <TableHead className="text-right">Cmt</TableHead>
                      <TableHead className="text-right">Điểm</TableHead>
                      <TableHead className="text-right"><ThumbsUp className="inline size-3" /></TableHead>
                      <TableHead className="text-right"><ThumbsDown className="inline size-3" /></TableHead>
                      <TableHead className="text-right"><Minus className="inline size-3" /></TableHead>
                      <TableHead className="w-10"></TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {svmRows.map((v, idx) => (
                      <TableRow key={v.videoId || idx} className="cursor-pointer" onClick={() => openSvmDetail(v?.videoId)}>
                        <TableCell className="text-muted-foreground text-xs">{idx + 1}</TableCell>
                        <TableCell className="max-w-[220px]">
                          <span className="block truncate text-xs" title={v?.desc || ''}>
                            {v?.desc || v?.videoId || '—'}
                          </span>
                        </TableCell>
                        <TableCell className="text-right tabular-nums text-xs">{num(v?.count || 0)}</TableCell>
                        <TableCell className="text-right text-xs"><ScoreDisplay score={Number(v?.avgScore || 0)} /></TableCell>
                        <TableCell className="text-right text-xs text-emerald-400">{num(v?.positive || 0)}</TableCell>
                        <TableCell className="text-right text-xs text-red-400">{num(v?.negative || 0)}</TableCell>
                        <TableCell className="text-right text-xs text-zinc-400">{num(v?.neutral || 0)}</TableCell>
                        <TableCell>
                          <Button variant="ghost" size="icon" className="size-6">
                            <BarChart3 className="size-3 text-cyan-400" />
                          </Button>
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </div>
            </div>
          </CardContent>
        </Card>
      )}

      {/* ══════════════════════════════════════════════════
          4. GEMINI AI
         ══════════════════════════════════════════════════ */}
      <Card>
        <CardHeader className="border-b border-border/50">
          <CardTitle className="flex items-center gap-2 text-sm">
            <Bot className="size-4 text-purple-600 dark:text-purple-400" />
            Phân tích sắc thái AI (Gemini)
          </CardTitle>
          <CardAction className="flex gap-2">
            {geminiData && (
              <Button size="sm" variant="outline" onClick={clearGeminiCache} className="gap-1.5">
                <Trash2 className="size-3" /> Xóa cache
              </Button>
            )}
            <Button size="sm" variant="secondary" disabled={geminiLoading} onClick={() => runGeminiAnalysis()} className="gap-1.5">
              {geminiLoading
                ? <><Loader2 className="size-3.5 animate-spin" /> Đang chạy Gemini...</>
                : geminiData
                  ? <><RefreshCw className="size-3.5" /> Phân tích lại</>
                  : <><PlayCircle className="size-3.5" /> Chạy Gemini AI</>
              }
            </Button>
          </CardAction>
        </CardHeader>    

        <CardContent>
          {/* Progress */}
          {geminiLoading && (
            <div className="space-y-2">
              <p className="text-xs text-muted-foreground">{geminiProgress.label}</p>
              <Progress value={geminiProgress.pct} className="h-1.5" />
            </div>
          )}

          {/* Error */}
          {!!geminiError && (
            <Alert variant="destructive">
              <AlertCircle className="size-4" />
              <AlertDescription>{geminiError}</AlertDescription>
            </Alert>
          )}

          {/* Empty state */}
          {!geminiData && !geminiLoading && !geminiError && (
            <div className="flex flex-col items-center gap-3 py-10 text-muted-foreground">
              <Bot className="size-10 opacity-30" />
              <p className="text-sm text-center">
                Nhấn <strong>Chạy Gemini AI</strong> để phân tích sắc thái bằng AI.
                <br />
                <span className="text-xs opacity-60">Kết quả sẽ được cache lại. Cần GEMINI_API_KEY trong .env.</span>
              </p>
            </div>
          )}

          {/* Results */}
          {!!geminiData && !geminiLoading && (() => {
            const gTotal = Number(geminiData.overview?.total || 0)
            const gPos = Number(geminiData.overview?.positive || 0)
            const gNeg = Number(geminiData.overview?.negative || 0)
            const gNeu = Number(geminiData.overview?.neutral || 0)
            const gAvg = Number(geminiData.overview?.avgScore || 0)
            const gPosPct = gTotal ? Number(((gPos / gTotal) * 100).toFixed(1)) : 0
            const gNegPct = gTotal ? Number(((gNeg / gTotal) * 100).toFixed(1)) : 0
            const gNeuPct = gTotal ? Number(((gNeu / gTotal) * 100).toFixed(1)) : 0

            return (
              <div className="space-y-5">
                {/* Meta info */}
                <div className="flex items-center justify-between">
                  <p className="text-xs text-muted-foreground">
                    📅 {geminiData.analyzedAt ? new Date(geminiData.analyzedAt).toLocaleString('vi-VN') : '—'}
                    {' · '}{num(gTotal)} bình luận
                    {geminiData.errors > 0 && <span className="text-amber-500"> · {geminiData.errors} lỗi</span>}
                  </p>
                  <Badge variant="outline" className="gap-1 text-purple-600 dark:text-purple-400 border-purple-400/30 text-[10px]">
                    <Zap className="size-2.5" /> Gemini AI
                  </Badge>
                </div>

                {/* Overview stats */}
                <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
                  <StatCard icon={MessageCircle} label="Tổng bình luận" value={gTotal} color="text-cyan-600 dark:text-cyan-400" />
                  <StatCard icon={ThumbsUp} label="Tích cực" value={gPos} color="text-emerald-600 dark:text-emerald-400" />
                  <StatCard icon={ThumbsDown} label="Tiêu cực" value={gNeg} color="text-red-600 dark:text-red-400" />
                  <StatCard icon={Minus} label="Trung lập" value={gNeu} color="text-zinc-500 dark:text-zinc-400" />
                  <StatCard icon={Target} label="Điểm TB" value={gAvg} color="text-amber-600 dark:text-amber-400" raw />
                </div>

                {/* Score circle + Distribution bars */}
                <div className="grid gap-3 sm:grid-cols-[160px_1fr]">
                  <div className="flex flex-col items-center justify-center rounded-lg border bg-secondary/20 p-4">
                    <div className={cn(
                      'flex size-14 items-center justify-center rounded-full border-[3px] text-base font-extrabold',
                      gAvg > 0.05 ? 'border-emerald-500 text-emerald-500'
                        : gAvg < -0.05 ? 'border-red-500 text-red-500'
                          : 'border-zinc-500 text-zinc-400'
                    )}>
                      {gAvg.toFixed(2)}
                    </div>
                    <span className="mt-2 text-[10px] text-muted-foreground">Điểm cảm xúc TB</span>
                  </div>
                  <div className="space-y-2 rounded-lg border bg-secondary/20 p-4">
                    <DistributionBar label="😊 Tích cực" pct={gPosPct} color="#0bda50" />
                    <DistributionBar label="😐 Trung lập" pct={gNeuPct} color="#777" />
                    <DistributionBar label="😔 Tiêu cực" pct={gNegPct} color="#ff4444" />
                  </div>
                </div>

                <Separator />

                {/* Top Positive & Negative comments */}
                {((geminiData.topPositive || []).length > 0 || (geminiData.topNegative || []).length > 0) && (
                  <div className="grid gap-3 sm:grid-cols-2">
                    {/* Top Positive */}
                    <div className="space-y-2">
                      <p className="text-xs font-semibold text-emerald-600 dark:text-emerald-400 flex items-center gap-1.5">
                        <ThumbsUp className="size-3" /> Top bình luận tích cực
                      </p>
                      <div className="space-y-1.5 max-h-[220px] overflow-y-auto">
                        {(geminiData.topPositive || []).slice(0, 5).map((c, idx) => (
                          <div key={`gp-${idx}`} className="rounded-md border border-emerald-500/20 bg-emerald-500/5 px-3 py-2">
                            <div className="flex items-center justify-between">
                              <span className="text-[10px] font-semibold text-emerald-600 dark:text-emerald-400">{c?.nickname || 'Ẩn danh'}</span>
                              <Badge variant="secondary" className="text-[10px] px-1.5 py-0 bg-emerald-500/15 text-emerald-600 dark:text-emerald-400">
                                +{Number(c?.score || 0).toFixed(2)}
                              </Badge>
                            </div>
                            <p className="mt-1 text-xs leading-relaxed break-words">{c?.text || ''}</p>
                            {c?.likes > 0 && <span className="text-[10px] text-muted-foreground"><Heart className="inline size-2.5" /> {c.likes}</span>}
                          </div>
                        ))}
                      </div>
                    </div>

                    {/* Top Negative */}
                    <div className="space-y-2">
                      <p className="text-xs font-semibold text-red-600 dark:text-red-400 flex items-center gap-1.5">
                        <ThumbsDown className="size-3" /> Top bình luận tiêu cực
                      </p>
                      <div className="space-y-1.5 max-h-[220px] overflow-y-auto">
                        {(geminiData.topNegative || []).slice(0, 5).map((c, idx) => (
                          <div key={`gn-${idx}`} className="rounded-md border border-red-500/20 bg-red-500/5 px-3 py-2">
                            <div className="flex items-center justify-between">
                              <span className="text-[10px] font-semibold text-red-600 dark:text-red-400">{c?.nickname || 'Ẩn danh'}</span>
                              <Badge variant="secondary" className="text-[10px] px-1.5 py-0 bg-red-500/15 text-red-600 dark:text-red-400">
                                {Number(c?.score || 0).toFixed(2)}
                              </Badge>
                            </div>
                            <p className="mt-1 text-xs leading-relaxed break-words">{c?.text || ''}</p>
                            {c?.likes > 0 && <span className="text-[10px] text-muted-foreground"><Heart className="inline size-2.5" /> {c.likes}</span>}
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                )}

                <Separator />

                {/* By-video table */}
                {(geminiData.byVideo || []).length > 0 && (
                  <div>
                    <p className="text-xs font-semibold mb-2 flex items-center gap-1.5 text-muted-foreground">
                      <BarChart3 className="size-3" /> Chi tiết theo video
                    </p>
                    <div className="max-h-[340px] overflow-auto rounded-md border">
                      <Table>
                        <TableHeader className="bg-zinc-100 dark:bg-zinc-800/50">
                          <TableRow>
                            <TableHead className="w-8">#</TableHead>
                            <TableHead>Video</TableHead>
                            <TableHead className="text-right">Cmt</TableHead>
                            <TableHead className="text-right">Điểm</TableHead>
                            <TableHead className="text-right"><ThumbsUp className="inline size-3" /></TableHead>
                            <TableHead className="text-right"><ThumbsDown className="inline size-3" /></TableHead>
                            <TableHead className="text-right"><Minus className="inline size-3" /></TableHead>
                          </TableRow>
                        </TableHeader>
                        <TableBody>
                          {(geminiData.byVideo || []).map((v, idx) => (
                            <TableRow key={v.videoId || idx}>
                              <TableCell className="text-muted-foreground text-xs">{idx + 1}</TableCell>
                              <TableCell className="max-w-[220px]">
                                <span className="block truncate text-xs" title={v?.desc || ''}>
                                  {v?.desc || v?.videoId || '—'}
                                </span>
                              </TableCell>
                              <TableCell className="text-right tabular-nums text-xs">{num(v?.count || 0)}</TableCell>
                              <TableCell className="text-right text-xs"><ScoreDisplay score={Number(v?.avgScore || 0)} /></TableCell>
                              <TableCell className="text-right text-xs text-emerald-600 dark:text-emerald-400">{num(v?.positive || 0)}</TableCell>
                              <TableCell className="text-right text-xs text-red-600 dark:text-red-400">{num(v?.negative || 0)}</TableCell>
                              <TableCell className="text-right text-xs text-zinc-500 dark:text-zinc-400">{num(v?.neutral || 0)}</TableCell>
                            </TableRow>
                          ))}
                        </TableBody>
                      </Table>
                    </div>
                  </div>
                )}
              </div>
            )
          })()}
        </CardContent>
      </Card>

      {/* ══════════════════════════════════════════════════
          5. SVM DETAIL DIALOG
         ══════════════════════════════════════════════════ */}
      <Dialog open={svmDetail.open} onOpenChange={(open) => { if (!open) closeSvmDetail() }}>
        <DialogContent className="sm:max-w-2xl max-h-[85vh] overflow-y-auto">
          <DialogHeader>
            <DialogTitle className="flex items-center gap-2">
              <BarChart3 className="size-4 text-cyan-600 dark:text-cyan-400" />
              Chi tiết SVM theo video
            </DialogTitle>
            <DialogDescription className="font-mono text-xs">
              {svmDetail.videoId || '—'}
            </DialogDescription>
          </DialogHeader>

          {svmDetail.loading && (
            <div className="flex flex-col items-center gap-3 py-10">
              <Loader2 className="size-8 animate-spin text-muted-foreground" />
              <p className="text-sm text-muted-foreground">Đang tải chi tiết video...</p>
            </div>
          )}

          {!svmDetail.loading && !!svmDetail.error && (
            <Alert variant="destructive">
              <AlertCircle className="size-4" />
              <AlertDescription>{svmDetail.error}</AlertDescription>
            </Alert>
          )}

          {!svmDetail.loading && !svmDetail.error && svmDetail.data && (
            <div className="space-y-4">
              {/* Description + engine */}
              <p className="text-xs text-muted-foreground line-clamp-2" title={svmDetail.data?.desc || ''}>
                {svmDetail.data?.desc || '(không có mô tả)'}
              </p>

              <div className="flex flex-wrap items-center gap-2">
                <Badge variant="outline" className="gap-1 text-cyan-400 border-cyan-400/30 text-[10px]">
                  <Zap className="size-2.5" /> {svmDetail.data?.engineLabel || 'SVM (Linear)'}
                </Badge>
                {svmDetail.data?.overview?.avgConfidence > 0 && (
                  <span className="text-[10px] text-muted-foreground">
                    Confidence TB: {(svmDetail.data.overview.avgConfidence * 100).toFixed(1)}%
                  </span>
                )}
                {svmDetail.data?.overview?.sentimentRatio != null && (
                  <span className="text-[10px] text-muted-foreground">
                    Tỷ lệ tích cực: {svmDetail.data.overview.sentimentRatio}%
                  </span>
                )}
              </div>

              {/* Stats */}
              <div className="grid grid-cols-3 gap-2 sm:grid-cols-5">
                <StatCard icon={MessageCircle} label="Tổng" value={svmDetail.data?.overview?.total || 0} color="text-cyan-400" />
                <StatCard icon={ThumbsUp} label="Tích cực" value={svmDetail.data?.overview?.positive || 0} color="text-emerald-400" />
                <StatCard icon={ThumbsDown} label="Tiêu cực" value={svmDetail.data?.overview?.negative || 0} color="text-red-400" />
                <StatCard icon={Minus} label="Trung lập" value={svmDetail.data?.overview?.neutral || 0} color="text-zinc-400" />
                <StatCard icon={Target} label="Avg score" value={svmDetail.data?.overview?.avgScore || 0} color="text-amber-400" raw />
              </div>

              {/* Distribution */}
              {!!(svmDetail.data?.distribution || []).length && (
                <div className="space-y-2 rounded-lg border bg-secondary/20 p-3">
                  {(svmDetail.data.distribution).map((d, idx) => {
                    const label = d?.label || d?.range || `Nhóm ${idx + 1}`
                    const percentage = Number(d?.percentage ?? 0)
                    const count = Number(d?.count || 0)
                    const color = String(label).toLowerCase().includes('pos') ? '#0bda50'
                      : String(label).toLowerCase().includes('neg') ? '#ff4444' : '#777'
                    return (
                      <div key={`${label}-${idx}`} className="space-y-1">
                        <div className="flex items-center justify-between text-xs">
                          <span>{label}</span>
                          <span className="font-semibold">{count} ({percentage.toFixed(1)}%)</span>
                        </div>
                        <div className="h-1.5 rounded-full bg-secondary overflow-hidden">
                          <div className="h-full rounded-full transition-all" style={{ width: `${percentage}%`, background: color }} />
                        </div>
                      </div>
                    )
                  })}
                </div>
              )}

              {/* Comment tabs */}
              <Tabs defaultValue="all" value={svmDetail.tab} onValueChange={(v) => setSvmDetail((prev) => ({ ...prev, tab: v }))}>
                <TabsList>
                  <TabsTrigger value="all">Tất cả</TabsTrigger>
                  <TabsTrigger value="pos">Tích cực</TabsTrigger>
                  <TabsTrigger value="neg">Tiêu cực</TabsTrigger>
                </TabsList>

                {['all', 'pos', 'neg'].map((tabKey) => {
                  const all = svmDetail.data?.comments || []
                  const pos = svmDetail.data?.topPositive || []
                  const neg = svmDetail.data?.topNegative || []
                  const list = tabKey === 'pos' ? pos : tabKey === 'neg' ? neg : all

                  return (
                    <TabsContent key={tabKey} value={tabKey}>
                      <div className="max-h-[280px] overflow-y-auto space-y-1">
                        {!list.length ? (
                          <p className="py-8 text-center text-sm text-muted-foreground">Không có bình luận trong nhóm này.</p>
                        ) : (
                          list.map((c, idx) => {
                            const score = Number(c?.score || 0)
                            const scoreCls = score > 0.05 ? 'bg-emerald-500/15 text-emerald-400' : score < -0.05 ? 'bg-red-500/15 text-red-400' : 'bg-zinc-500/15 text-zinc-400'
                            return (
                              <div key={`${c?.nickname || 'n'}-${idx}`} className="rounded-md border border-border/40 bg-secondary/10 px-3 py-2">
                                <div className="text-[11px] font-semibold text-cyan-400">{c?.nickname || 'Ẩn danh'}</div>
                                <p className="mt-1 text-xs leading-relaxed break-words">{c?.text || ''}</p>
                                <div className="mt-1.5 flex items-center gap-2 text-[10px] text-muted-foreground">
                                  <Badge variant="secondary" className={cn('text-[10px] px-1.5 py-0', scoreCls)}>
                                    {score > 0 ? '+' : ''}{score.toFixed(3)}
                                  </Badge>
                                  <span><Heart className="inline size-2.5" /> {num(c?.likes || 0)}</span>
                                </div>
                              </div>
                            )
                          })
                        )}
                      </div>
                    </TabsContent>
                  )
                })}
              </Tabs>
            </div>
          )}
        </DialogContent>
      </Dialog>

      {/* ══════════════════════════════════════════════════
          6. GEMINI PROGRESS / RESULT DIALOG
         ══════════════════════════════════════════════════ */}
      <Dialog open={geminiDialog.open} onOpenChange={(open) => { if (!open && !geminiLoading) setGeminiDialog({ open: false, videoId: '' }) }}>
        <DialogContent className="sm:max-w-2xl max-h-[85vh] overflow-y-auto">
          <DialogHeader>
            <DialogTitle className="flex items-center gap-2">
              <Bot className="size-4 text-purple-600 dark:text-purple-400" />
              Phân tích Gemini AI
            </DialogTitle>
            <DialogDescription>
              {geminiDialog.videoId ? `Video: ${String(geminiDialog.videoId).slice(-12)}` : 'Tất cả video'}
            </DialogDescription>
          </DialogHeader>

          {/* Loading / Progress */}
          {geminiLoading && (
            <div className="space-y-3 py-4">
              <div className="flex items-center gap-3">
                <Loader2 className="size-5 animate-spin text-purple-500" />
                <span className="text-sm">Đang phân tích...</span>
              </div>
              <Progress value={geminiProgress.pct} className="h-1.5" />
              <p className="text-xs text-muted-foreground">{geminiProgress.label}</p>
            </div>
          )}

          {/* Error */}
          {!!geminiError && !geminiLoading && (
            <Alert variant="destructive">
              <AlertCircle className="size-4" />
              <AlertDescription>{geminiError}</AlertDescription>
            </Alert>
          )}

          {/* Full Results */}
          {!!geminiData && !geminiLoading && !geminiError && (() => {
            const gd = geminiData
            const gTotal = Number(gd.overview?.total || 0)
            const gPos = Number(gd.overview?.positive || 0)
            const gNeg = Number(gd.overview?.negative || 0)
            const gNeu = Number(gd.overview?.neutral || 0)
            const gAvg = Number(gd.overview?.avgScore || 0)
            const gPosPct = gTotal ? Number(((gPos / gTotal) * 100).toFixed(1)) : 0
            const gNegPct = gTotal ? Number(((gNeg / gTotal) * 100).toFixed(1)) : 0
            const gNeuPct = gTotal ? Number(((gNeu / gTotal) * 100).toFixed(1)) : 0

            return (
              <div className="space-y-4">
                {/* Header badge */}
                <div className="flex items-center gap-2 text-sm text-emerald-500 font-medium">
                  <ThumbsUp className="size-4" /> Hoàn thành!
                  <span className="text-xs text-muted-foreground ml-auto">
                    {gd.analyzedAt ? new Date(gd.analyzedAt).toLocaleString('vi-VN') : ''}
                  </span>
                </div>

                {/* Stat cards */}
                <div className="grid grid-cols-5 gap-1.5">
                  {[
                    { label: 'Tổng', value: gTotal, color: 'text-cyan-600 dark:text-cyan-400' },
                    { label: 'Tích cực', value: gPos, color: 'text-emerald-500' },
                    { label: 'Tiêu cực', value: gNeg, color: 'text-red-500' },
                    { label: 'Trung lập', value: gNeu, color: 'text-zinc-500' },
                    { label: 'Điểm TB', value: gAvg.toFixed(3), color: 'text-amber-500', raw: true },
                  ].map(s => (
                    <div key={s.label} className="rounded-lg border bg-secondary/20 p-2 text-center">
                      <div className={cn('text-base font-bold tabular-nums', s.color)}>{s.raw ? s.value : num(s.value)}</div>
                      <div className="text-[9px] text-muted-foreground">{s.label}</div>
                    </div>
                  ))}
                </div>

                {/* Score circle + Distribution bars */}
                <div className="grid gap-3 sm:grid-cols-[120px_1fr]">
                  <div className="flex flex-col items-center justify-center rounded-lg border bg-secondary/20 p-3">
                    <div className={cn(
                      'flex size-12 items-center justify-center rounded-full border-[3px] text-sm font-extrabold',
                      gAvg > 0.05 ? 'border-emerald-500 text-emerald-500'
                        : gAvg < -0.05 ? 'border-red-500 text-red-500'
                          : 'border-zinc-500 text-zinc-400'
                    )}>
                      {gAvg.toFixed(2)}
                    </div>
                    <span className="mt-1 text-[9px] text-muted-foreground">Cảm xúc TB</span>
                  </div>
                  <div className="space-y-2 rounded-lg border bg-secondary/20 p-3">
                    <DistributionBar label="😊 Tích cực" pct={gPosPct} color="#0bda50" />
                    <DistributionBar label="😐 Trung lập" pct={gNeuPct} color="#777" />
                    <DistributionBar label="😔 Tiêu cực" pct={gNegPct} color="#ff4444" />
                  </div>
                </div>

                {/* Top Positive & Negative */}
                {((gd.topPositive || []).length > 0 || (gd.topNegative || []).length > 0) && (
                  <>
                    <Separator />
                    <div className="grid gap-3 sm:grid-cols-2">
                      {/* Top Positive */}
                      <div className="space-y-1.5">
                        <p className="text-xs font-semibold text-emerald-600 dark:text-emerald-400 flex items-center gap-1">
                          <ThumbsUp className="size-3" /> Top bình luận tích cực
                        </p>
                        <div className="space-y-1 max-h-[180px] overflow-y-auto">
                          {(gd.topPositive || []).slice(0, 5).map((c, idx) => (
                            <div key={`dp-${idx}`} className="rounded border border-emerald-500/20 bg-emerald-500/5 px-2.5 py-1.5">
                              <div className="flex items-center justify-between">
                                <span className="text-[10px] font-semibold text-emerald-600 dark:text-emerald-400">{c?.nickname || 'Ẩn danh'}</span>
                                <Badge variant="secondary" className="text-[9px] px-1 py-0 bg-emerald-500/15 text-emerald-600 dark:text-emerald-400">
                                  +{Number(c?.score || 0).toFixed(2)}
                                </Badge>
                              </div>
                              <p className="mt-0.5 text-[11px] leading-relaxed break-words">{c?.text || ''}</p>
                              {c?.likes > 0 && <span className="text-[9px] text-muted-foreground"><Heart className="inline size-2" /> {c.likes}</span>}
                            </div>
                          ))}
                        </div>
                      </div>

                      {/* Top Negative */}
                      <div className="space-y-1.5">
                        <p className="text-xs font-semibold text-red-600 dark:text-red-400 flex items-center gap-1">
                          <ThumbsDown className="size-3" /> Top bình luận tiêu cực
                        </p>
                        <div className="space-y-1 max-h-[180px] overflow-y-auto">
                          {(gd.topNegative || []).slice(0, 5).map((c, idx) => (
                            <div key={`dn-${idx}`} className="rounded border border-red-500/20 bg-red-500/5 px-2.5 py-1.5">
                              <div className="flex items-center justify-between">
                                <span className="text-[10px] font-semibold text-red-600 dark:text-red-400">{c?.nickname || 'Ẩn danh'}</span>
                                <Badge variant="secondary" className="text-[9px] px-1 py-0 bg-red-500/15 text-red-600 dark:text-red-400">
                                  {Number(c?.score || 0).toFixed(2)}
                                </Badge>
                              </div>
                              <p className="mt-0.5 text-[11px] leading-relaxed break-words">{c?.text || ''}</p>
                              {c?.likes > 0 && <span className="text-[9px] text-muted-foreground"><Heart className="inline size-2" /> {c.likes}</span>}
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>
                  </>
                )}

                {/* By-video table */}
                {(gd.byVideo || []).length > 0 && (
                  <>
                    <Separator />
                    <div>
                      <p className="text-xs font-semibold mb-1.5 flex items-center gap-1 text-muted-foreground">
                        <BarChart3 className="size-3" /> Chi tiết theo video
                      </p>
                      <div className="max-h-[200px] overflow-auto rounded-md border">
                        <Table>
                          <TableHeader className="bg-zinc-100 dark:bg-zinc-800/50">
                            <TableRow>
                              <TableHead className="w-6 text-xs">#</TableHead>
                              <TableHead className="text-xs">Video</TableHead>
                              <TableHead className="text-right text-xs">Cmt</TableHead>
                              <TableHead className="text-right text-xs">Điểm</TableHead>
                              <TableHead className="text-right text-xs">👍</TableHead>
                              <TableHead className="text-right text-xs">👎</TableHead>
                              <TableHead className="text-right text-xs">➖</TableHead>
                            </TableRow>
                          </TableHeader>
                          <TableBody>
                            {(gd.byVideo || []).map((v, idx) => (
                              <TableRow key={v.videoId || idx}>
                                <TableCell className="text-muted-foreground text-[10px]">{idx + 1}</TableCell>
                                <TableCell className="max-w-[180px]">
                                  <span className="block truncate text-[11px]" title={v?.desc || ''}>{v?.desc || v?.videoId || '—'}</span>
                                </TableCell>
                                <TableCell className="text-right tabular-nums text-[11px]">{num(v?.count || 0)}</TableCell>
                                <TableCell className="text-right text-[11px]"><ScoreDisplay score={Number(v?.avgScore || 0)} /></TableCell>
                                <TableCell className="text-right text-[11px] text-emerald-500">{v?.positive || 0}</TableCell>
                                <TableCell className="text-right text-[11px] text-red-500">{v?.negative || 0}</TableCell>
                                <TableCell className="text-right text-[11px] text-zinc-500">{v?.neutral || 0}</TableCell>
                              </TableRow>
                            ))}
                          </TableBody>
                        </Table>
                      </div>
                    </div>
                  </>
                )}

                <Button variant="outline" size="sm" className="w-full mt-2" onClick={() => setGeminiDialog({ open: false, videoId: '' })}>
                  Đóng
                </Button>
              </div>
            )
          })()}
        </DialogContent>
      </Dialog>
    </div>
  )
}
