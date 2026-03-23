import { useEffect, useMemo, useRef, useState } from 'react'
import {
  Moon, Sun, Play, Square, RefreshCw, Download, Search, Eye, Heart,
  MessageCircle, Share2, Bookmark, Film, PenLine, Settings, Terminal,
  BarChart3, Globe, Loader2, ChevronDown, Monitor, Clock,
} from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle, CardAction } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Input } from '@/components/ui/input'
import { Tabs, TabsList, TabsTrigger, TabsContent } from '@/components/ui/tabs'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription } from '@/components/ui/dialog'
import { Separator } from '@/components/ui/separator'
import { cn } from '@/lib/utils'
import { useTheme } from '@/components/ThemeProvider'
import AnalysisTab from './AnalysisTab'

/* ── constants ────────────────────────────────────────── */

const DEFAULT_CONFIG = {
  profile: 'https://www.tiktok.com/@travinhuniversity',
  maxPages: 20,
  scrollDelay: 2000,
  headless: false,
  fetchComments: true,
  commentCount: 0,
  maxCommentPages: 0,
  commentConcurrency: 3,
}

function num(n) {
  return Number(n || 0).toLocaleString('vi-VN')
}

function timeNow() {
  return new Date().toLocaleTimeString('vi-VN')
}

/* ── small components ─────────────────────────────────── */

function SidebarField({ label, hint, children }) {
  return (
    <div className="space-y-1.5">
      <label className="text-xs font-medium text-muted-foreground">{label}</label>
      {children}
      {hint && <p className="text-[10px] text-muted-foreground/60">{hint}</p>}
    </div>
  )
}

function StatCard({ icon: Icon, label, value, color }) {
  return (
    <div className="flex flex-col items-center gap-1 rounded-lg border bg-card px-3 py-3 text-center transition-all hover:bg-accent/50 hover:-translate-y-0.5 hover:shadow-md">
      <span className={cn('text-xl font-extrabold tracking-tight tabular-nums', color)}>
        {num(value)}
      </span>
      <span className="flex items-center gap-1 text-[10px] text-muted-foreground uppercase tracking-wide">
        {Icon && <Icon className="size-3" />} {label}
      </span>
    </div>
  )
}

/* ── Main Dashboard ───────────────────────────────────── */

export default function Dashboard() {
  const { theme, setTheme } = useTheme()

  const [config, setConfig] = useState(DEFAULT_CONFIG)
  const [status, setStatus] = useState({ running: false, text: 'Sẵn sàng', sub: '' })
  const [activeTab, setActiveTab] = useState('results')
  const [videos, setVideos] = useState([])
  const [totals, setTotals] = useState(null)
  const [totalCommentsCrawled, setTotalCommentsCrawled] = useState(0)
  const [search, setSearch] = useState('')
  const [sortBy, setSortBy] = useState('')
  const [logs, setLogs] = useState([])
  const [autoScrollLog, setAutoScrollLog] = useState(true)
  const [commentsModal, setCommentsModal] = useState({ open: false, videoId: '', comments: [], query: '' })

  const eventSourceRef = useRef(null)
  const logRef = useRef(null)

  /* ── core functions ──────────────────────────────────── */

  const setRunning = (running) => {
    setStatus((prev) => ({ ...prev, running, text: running ? 'Đang crawl...' : 'Sẵn sàng' }))
  }

  const appendLog = (entry) => {
    setLogs((prev) => [...prev, {
      type: entry?.type || 'log',
      msg: entry?.msg || '',
      time: entry?.time || timeNow(),
    }])
  }

  const connectSSE = () => {
    if (eventSourceRef.current) { eventSourceRef.current.close(); eventSourceRef.current = null }
    const src = new EventSource('/crawl/stream')
    src.onmessage = (e) => {
      try {
        const data = JSON.parse(e.data)
        appendLog(data)
        if (data?.type === 'done') { setRunning(false); loadData() }
      } catch {
        appendLog({ type: 'warn', msg: 'Không đọc được sự kiện SSE.', time: timeNow() })
      }
    }
    src.onerror = () => appendLog({ type: 'warn', msg: 'SSE mất kết nối, đang thử lại...', time: timeNow() })
    eventSourceRef.current = src
  }

  const loadData = async () => {
    try {
      const res = await fetch('/data')
      const data = await res.json()
      setVideos(data?.videos || [])
      setTotals(data?.total || null)
      setTotalCommentsCrawled(data?.totalCommentsCrawled || 0)
      if (data?.profile) {
        const timePart = data?.crawledAt ? ` · ${new Date(data.crawledAt).toLocaleString('vi-VN')}` : ''
        setStatus((prev) => ({ ...prev, sub: `${data.profile}${timePart}` }))
      }
    } catch (err) {
      appendLog({ type: 'error', msg: `Lỗi tải dữ liệu: ${err.message}`, time: timeNow() })
    }
  }

  const startCrawl = async () => {
    setRunning(true)
    setActiveTab('log')
    connectSSE()
    try {
      const res = await fetch('/crawl/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          profile: config.profile.trim(),
          maxPages: Number(config.maxPages),
          scrollDelay: Number(config.scrollDelay),
          headless: Boolean(config.headless),
          fetchComments: Boolean(config.fetchComments),
          commentCount: Number(config.commentCount),
          maxCommentPages: Number(config.maxCommentPages),
          commentConcurrency: Number(config.commentConcurrency),
        }),
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({ error: 'Lỗi không xác định.' }))
        throw new Error(err.error || 'Không thể bắt đầu crawl')
      }
    } catch (err) {
      appendLog({ type: 'error', msg: `Không thể bắt đầu crawl: ${err.message}`, time: timeNow() })
      setRunning(false)
    }
  }

  const stopCrawl = async () => {
    try { await fetch('/crawl/stop', { method: 'POST' }) }
    catch (err) { appendLog({ type: 'warn', msg: `Không gửi được lệnh dừng: ${err.message}`, time: timeNow() }) }
  }

  const openComments = (video) => {
    setCommentsModal({ open: true, videoId: video.videoId, comments: video.commentList || [], query: '' })
  }
  const closeComments = () => setCommentsModal({ open: false, videoId: '', comments: [], query: '' })

  /* ── computed ────────────────────────────────────────── */

  const filteredComments = useMemo(() => {
    const q = commentsModal.query.trim().toLowerCase()
    if (!q) return commentsModal.comments
    return commentsModal.comments.filter((c) => {
      const text = (c?.text || '').toLowerCase()
      const nickname = (c?.nickname || '').toLowerCase()
      return text.includes(q) || nickname.includes(q)
    })
  }, [commentsModal.comments, commentsModal.query])

  const tableRows = useMemo(() => {
    const q = search.trim().toLowerCase()
    const rows = q ? videos.filter((v) => (v?.desc || '').toLowerCase().includes(q)) : [...videos]
    if (sortBy) rows.sort((a, b) => (Number(b?.[sortBy]) || 0) - (Number(a?.[sortBy]) || 0))
    return rows
  }, [videos, search, sortBy])

  const stats = useMemo(() => {
    if (!videos.length) return []
    return [
      { label: 'Video', val: videos.length, icon: Film, color: 'text-rose-400' },
      { label: 'Lượt xem', val: totals?.views || 0, icon: Eye, color: 'text-cyan-400' },
      { label: 'Thích', val: totals?.likes || 0, icon: Heart, color: 'text-pink-400' },
      { label: 'Bình luận', val: totals?.comments || 0, icon: MessageCircle, color: 'text-blue-400' },
      { label: 'Chia sẻ', val: totals?.shares || 0, icon: Share2, color: 'text-green-400' },
      { label: 'Lưu', val: totals?.collects || 0, icon: Bookmark, color: 'text-amber-400' },
      { label: 'Bình luận đã lấy', val: totalCommentsCrawled, icon: PenLine, color: 'text-purple-400' },
    ]
  }, [videos.length, totals, totalCommentsCrawled])

  /* ── effects ─────────────────────────────────────────── */

  useEffect(() => {
    connectSSE()
    loadData()
    const id = setInterval(async () => {
      try {
        const res = await fetch('/crawl/status')
        const data = await res.json()
        setRunning(Boolean(data?.running))
      } catch {}
    }, 4000)
    return () => {
      clearInterval(id)
      if (eventSourceRef.current) { eventSourceRef.current.close(); eventSourceRef.current = null }
    }
  }, [])

  useEffect(() => {
    if (!autoScrollLog || !logRef.current) return
    logRef.current.scrollTop = logRef.current.scrollHeight
  }, [logs, autoScrollLog])

  const logColors = {
    info: 'text-sky-400',
    success: 'text-emerald-400',
    warn: 'text-amber-400',
    error: 'text-red-400',
    done: 'text-rose-400 font-bold',
    log: 'text-muted-foreground',
  }

  /* ── RENDER ══════════════════════════════════════════── */

  return (
    <div className="flex h-screen overflow-hidden bg-background text-foreground">
      {/* ── SIDEBAR ────────────────────────────────────── */}
      <aside className="flex w-[280px] flex-col border-r bg-sidebar text-sidebar-foreground shrink-0">
        {/* Sidebar header */}
        <div className="flex items-center gap-2.5 border-b px-4 py-3">
          <span className="text-xl">🎵</span>
          <div className="flex-1 min-w-0">
            <h1 className="text-sm font-bold truncate">TikTok Crawler</h1>
            <p className="text-[10px] text-muted-foreground">Dashboard</p>
          </div>
          <Badge variant="secondary" className="text-[9px] shrink-0">v2.0</Badge>
        </div>

        {/* Sidebar sections */}
        <div className="flex-1 overflow-y-auto p-3 space-y-4">
          {/* Config video */}
          <div className="space-y-3">
            <p className="text-[10px] font-bold uppercase tracking-widest text-muted-foreground flex items-center gap-1.5">
              <Settings className="size-3" /> Cấu hình video
            </p>
            <SidebarField label="URL Profile TikTok">
              <Input
                value={config.profile}
                placeholder="https://www.tiktok.com/@username"
                onChange={(e) => setConfig((prev) => ({ ...prev, profile: e.target.value }))}
                className="h-8 text-xs"
              />
            </SidebarField>
            <SidebarField label="Số trang tối đa">
              <Input
                type="number" min="1" max="100"
                value={config.maxPages}
                onChange={(e) => setConfig((prev) => ({ ...prev, maxPages: Number(e.target.value) || 1 }))}
                className="h-8 text-xs"
              />
            </SidebarField>
            <SidebarField label="Thời gian chờ cuộn (ms)">
              <Input
                type="number" min="500" step="500"
                value={config.scrollDelay}
                onChange={(e) => setConfig((prev) => ({ ...prev, scrollDelay: Number(e.target.value) || 500 }))}
                className="h-8 text-xs"
              />
            </SidebarField>
          </div>

          <Separator />

          {/* Comments config */}
          <div className="space-y-3">
            <p className="text-[10px] font-bold uppercase tracking-widest text-muted-foreground flex items-center gap-1.5">
              <MessageCircle className="size-3" /> Comments
            </p>
            <label className="flex items-center gap-2 cursor-pointer text-xs">
              <input
                type="checkbox"
                checked={config.fetchComments}
                onChange={(e) => setConfig((prev) => ({ ...prev, fetchComments: e.target.checked }))}
                className="accent-rose-500 size-3.5"
              />
              Lấy bình luận
            </label>

            {config.fetchComments && (
              <div className="space-y-3 pl-1">
                <SidebarField label="Số video lấy bình luận" hint="0 = lấy tất cả video.">
                  <Input
                    type="number" min="0"
                    value={config.commentCount}
                    onChange={(e) => setConfig((prev) => ({ ...prev, commentCount: Number(e.target.value) || 0 }))}
                    className="h-8 text-xs"
                  />
                </SidebarField>
                <SidebarField label="Số trang tối đa / video" hint="~20 cmt/trang. 0 = cuộn đến hết.">
                  <Input
                    type="number" min="0"
                    value={config.maxCommentPages}
                    onChange={(e) => setConfig((prev) => ({ ...prev, maxCommentPages: Number(e.target.value) || 0 }))}
                    className="h-8 text-xs"
                  />
                </SidebarField>
                <SidebarField label="Luồng song song (1-8)" hint="Khuyến nghị 3-5. Nhiều hơn tốn RAM.">
                  <Input
                    type="number" min="1" max="8"
                    value={config.commentConcurrency}
                    onChange={(e) => setConfig((prev) => ({ ...prev, commentConcurrency: Number(e.target.value) || 1 }))}
                    className="h-8 text-xs"
                  />
                </SidebarField>
              </div>
            )}
          </div>

          <Separator />

          {/* Browser config */}
          <div className="space-y-3">
            <p className="text-[10px] font-bold uppercase tracking-widest text-muted-foreground flex items-center gap-1.5">
              <Monitor className="size-3" /> Browser
            </p>
            <label className="flex items-center gap-2 cursor-pointer text-xs">
              <input
                type="checkbox"
                checked={config.headless}
                onChange={(e) => setConfig((prev) => ({ ...prev, headless: e.target.checked }))}
                className="accent-rose-500 size-3.5"
              />
              Headless (ẩn cửa sổ)
            </label>
          </div>
        </div>

        {/* Sidebar actions (pinned bottom) */}
        <div className="border-t p-3 space-y-2">
          <Button
            className="w-full gap-2 bg-rose-600 hover:bg-rose-700 text-white"
            onClick={startCrawl}
            disabled={status.running}
          >
            {status.running ? <Loader2 className="size-4 animate-spin" /> : <Play className="size-4" />}
            {status.running ? 'Đang crawl...' : 'Bắt đầu Crawl'}
          </Button>
          {status.running && (
            <Button variant="destructive" className="w-full gap-2" onClick={stopCrawl}>
              <Square className="size-4" /> Dừng Crawl
            </Button>
          )}
        </div>
      </aside>

      {/* ── MAIN AREA ─────────────────────────────────── */}
      <div className="flex flex-1 flex-col overflow-hidden">
        {/* Header */}
        <header className="flex h-12 items-center justify-between border-b bg-background/95 backdrop-blur px-4 shrink-0">
          <div className="flex items-center gap-3">
            <div className="flex items-center gap-2">
              <span className={cn(
                'size-2 rounded-full',
                status.running ? 'bg-emerald-400 animate-pulse' : 'bg-muted-foreground/40'
              )} />
              <span className="text-sm font-medium">{status.text}</span>
            </div>
            {status.sub && (
              <span className="text-xs text-muted-foreground max-w-[300px] truncate">
                {status.sub}
              </span>
            )}
          </div>

          <div className="flex items-center gap-2">
            <Button
              variant="ghost"
              size="icon"
              className="size-8"
              onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
              title={theme === 'dark' ? 'Chuyển sang chế độ sáng' : 'Chuyển sang chế độ tối'}
            >
              {theme === 'dark' ? <Sun className="size-4" /> : <Moon className="size-4" />}
            </Button>
          </div>
        </header>

        {/* Content */}
        <main className="flex-1 overflow-y-auto p-4 space-y-4">
          {/* Stats */}
          {!!stats.length && (
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-7">
              {stats.map((item) => (
                <StatCard key={item.label} icon={item.icon} label={item.label} value={item.val} color={item.color} />
              ))}
            </div>
          )}

          {/* Tabs */}
          <Tabs value={activeTab} onValueChange={setActiveTab}>
            <TabsList>
              <TabsTrigger value="results" className="gap-1.5 text-xs">
                <Film className="size-3.5" /> Danh sách video
              </TabsTrigger>
              <TabsTrigger value="log" className="gap-1.5 text-xs">
                <Terminal className="size-3.5" /> Log thời gian thực
              </TabsTrigger>
              <TabsTrigger value="analysis" className="gap-1.5 text-xs">
                <BarChart3 className="size-3.5" /> Phân tích
              </TabsTrigger>
            </TabsList>

            {/* ── Results Tab ── */}
            <TabsContent value="results">
              <Card>
                <CardHeader className="border-b border-border/50">
                  <CardTitle className="flex items-center gap-2 text-sm">
                    <Film className="size-4 text-rose-400" />
                    Danh sách Video
                  </CardTitle>
                  <CardAction className="flex gap-2 flex-wrap">
                    <Button size="sm" variant="outline" onClick={loadData} className="gap-1.5 text-xs">
                      <RefreshCw className="size-3" /> Tải lại
                    </Button>
                    <Button size="sm" variant="outline" asChild className="gap-1.5 text-xs">
                      <a href="/download/videos"><Download className="size-3" /> Videos CSV</a>
                    </Button>
                    <Button size="sm" variant="outline" asChild className="gap-1.5 text-xs">
                      <a href="/download/comments"><Download className="size-3" /> Comments CSV</a>
                    </Button>
                  </CardAction>
                </CardHeader>
                <CardContent className="space-y-3">
                  {/* Search + sort */}
                  <div className="flex items-center gap-3 flex-wrap">
                    <div className="relative flex-1 max-w-[220px]">
                      <Search className="absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground" />
                      <Input
                        placeholder="Tìm kiếm mô tả..."
                        value={search}
                        onChange={(e) => setSearch(e.target.value)}
                        className="pl-8 h-8 text-xs"
                      />
                    </div>
                    <select
                      value={sortBy}
                      onChange={(e) => setSortBy(e.target.value)}
                      className="h-8 rounded-md border bg-white px-2 text-xs text-zinc-900 outline-none focus:ring-2 focus:ring-ring dark:bg-zinc-900 dark:text-zinc-100"
                    >
                      <option value="">- Sắp xếp -</option>
                      <option value="views">Xem nhiều nhất</option>
                      <option value="likes">Thích nhiều nhất</option>
                      <option value="comments">Bình luận nhiều nhất</option>
                      <option value="shares">Chia sẻ nhiều nhất</option>
                      <option value="collects">Lưu nhiều nhất</option>
                      <option value="createTime">Mới nhất</option>
                    </select>
                  </div>

                  {/* Table */}
                  {!tableRows.length ? (
                    <div className="flex flex-col items-center gap-3 py-12 text-muted-foreground">
                      <Film className="size-10 opacity-30" />
                      <p className="text-sm text-center">
                        {videos.length === 0
                          ? <>Chưa có dữ liệu. Nhấn <strong>Bắt đầu Crawl</strong> để lấy.</>
                          : 'Không tìm thấy video khớp.'}
                      </p>
                    </div>
                  ) : (
                    <div className="max-h-[calc(100vh-320px)] overflow-auto rounded-md border">
                      <Table>
                        <TableHeader className="bg-zinc-100 dark:bg-zinc-800/50">
                          <TableRow>
                            <TableHead className="w-10">#</TableHead>
                            <TableHead>Video ID</TableHead>
                            <TableHead>Mô tả</TableHead>
                            <TableHead className="text-right"><Eye className="inline size-3 mr-1" />Xem</TableHead>
                            <TableHead className="text-right"><Heart className="inline size-3 mr-1" />Thích</TableHead>
                            <TableHead className="text-right"><MessageCircle className="inline size-3 mr-1" />Cmt</TableHead>
                            <TableHead className="text-right"><Share2 className="inline size-3 mr-1" />Chia sẻ</TableHead>
                            <TableHead className="text-right"><Bookmark className="inline size-3 mr-1" />Lưu</TableHead>
                            <TableHead className="text-right">ER</TableHead>
                            <TableHead><Clock className="inline size-3 mr-1" />Ngày</TableHead>
                            <TableHead>Cmt</TableHead>
                          </TableRow>
                        </TableHeader>
                        <TableBody>
                          {tableRows.map((v, idx) => {
                            const date = v?.createTime ? new Date(v.createTime * 1000).toLocaleDateString('vi-VN') : '—'
                            const cmtCount = v?.commentList?.length || 0
                            const er = Number(v?.views) > 0
                              ? `${(((Number(v.likes || 0) + Number(v.comments || 0) + Number(v.shares || 0)) / Number(v.views)) * 100).toFixed(2)}%`
                              : '—'
                            return (
                              <TableRow key={v.videoId || `${idx}-${v.desc}`}>
                                <TableCell className="text-muted-foreground text-xs">{idx + 1}</TableCell>
                                <TableCell className="font-mono text-[10px]">
                                  {v?.videoId ? (
                                    <a href={`https://www.tiktok.com/@_/video/${v.videoId}`} target="_blank" rel="noreferrer" className="text-cyan-600 hover:underline dark:text-cyan-400">
                                      {String(v.videoId).slice(-8)}
                                    </a>
                                  ) : '—'}
                                </TableCell>
                                <TableCell className="max-w-[200px]">
                                  <span className="block truncate text-xs" title={v?.desc || ''}>{v?.desc || <span className="text-muted-foreground">(trống)</span>}</span>
                                </TableCell>
                                <TableCell className="text-right text-xs tabular-nums text-cyan-600 dark:text-cyan-400">{num(v?.views)}</TableCell>
                                <TableCell className="text-right text-xs tabular-nums text-pink-600 dark:text-pink-400">{num(v?.likes)}</TableCell>
                                <TableCell className="text-right text-xs tabular-nums">{num(v?.comments)}</TableCell>
                                <TableCell className="text-right text-xs tabular-nums">{num(v?.shares)}</TableCell>
                                <TableCell className="text-right text-xs tabular-nums">{num(v?.collects)}</TableCell>
                                <TableCell className="text-right text-xs tabular-nums text-amber-400">{er}</TableCell>
                                <TableCell className="text-xs text-muted-foreground whitespace-nowrap">{date}</TableCell>
                                <TableCell>
                                  {cmtCount > 0 ? (
                                    <Button variant="ghost" size="sm" className="h-6 text-[11px] text-cyan-400 px-2" onClick={() => openComments(v)}>
                                      {cmtCount} cmt
                                    </Button>
                                  ) : (
                                    <span className="text-[11px] text-muted-foreground">—</span>
                                  )}
                                </TableCell>
                              </TableRow>
                            )
                          })}
                        </TableBody>
                      </Table>
                    </div>
                  )}
                </CardContent>
              </Card>
            </TabsContent>

            {/* ── Log Tab ── */}
            <TabsContent value="log">
              <Card>
                <CardHeader className="border-b border-border/50">
                  <CardTitle className="flex items-center gap-2 text-sm">
                    <Terminal className="size-4 text-emerald-400" />
                    Log thời gian thực
                  </CardTitle>
                  <CardAction className="flex items-center gap-3">
                    <label className="flex items-center gap-1.5 cursor-pointer text-xs text-muted-foreground">
                      <input
                        type="checkbox"
                        checked={autoScrollLog}
                        onChange={(e) => setAutoScrollLog(e.target.checked)}
                        className="accent-emerald-500 size-3"
                      />
                      Tự cuộn
                    </label>
                    <Button size="sm" variant="outline" onClick={() => setLogs([])} className="text-xs">
                      Xóa log
                    </Button>
                  </CardAction>
                </CardHeader>
                <CardContent>
                  <div
                    ref={logRef}
                    className="h-[480px] overflow-y-auto rounded-md border bg-zinc-950 dark:bg-zinc-950 p-3 font-mono text-xs leading-6"
                  >
                    {logs.map((line, idx) => (
                      <div key={`${line.time}-${idx}`}>
                        <span className="text-muted-foreground/50 mr-2 select-none">{line.time}</span>
                        <span className={logColors[line.type] || logColors.log}>{line.msg}</span>
                      </div>
                    ))}
                  </div>
                </CardContent>
              </Card>
            </TabsContent>

            {/* ── Analysis Tab ── */}
            <TabsContent value="analysis">
              <AnalysisTab videos={videos} openComments={openComments} />
            </TabsContent>
          </Tabs>
        </main>
      </div>

      {/* ── Comments Modal ─────────────────────────────── */}
      <Dialog open={commentsModal.open} onOpenChange={(open) => { if (!open) closeComments() }}>
        <DialogContent className="sm:max-w-xl max-h-[85vh]">
          <DialogHeader>
            <DialogTitle className="flex items-center gap-2">
              <MessageCircle className="size-4 text-cyan-400" />
              Danh sách Bình luận
            </DialogTitle>
            <DialogDescription>
              {commentsModal.videoId} · {commentsModal.comments.length} comments
            </DialogDescription>
          </DialogHeader>

          <div className="relative">
            <Search className="absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground" />
            <Input
              placeholder="Tìm trong bình luận..."
              value={commentsModal.query}
              onChange={(e) => setCommentsModal((prev) => ({ ...prev, query: e.target.value }))}
              className="pl-8 h-8 text-xs"
            />
          </div>

          <div className="max-h-[50vh] overflow-y-auto space-y-1">
            {!filteredComments.length ? (
              <div className="flex flex-col items-center gap-2 py-8 text-muted-foreground">
                <MessageCircle className="size-8 opacity-30" />
                <p className="text-sm">{commentsModal.query ? 'Không tìm thấy bình luận khớp.' : 'Không có bình luận nào.'}</p>
              </div>
            ) : (
              filteredComments.map((c, idx) => (
                <div key={`${c?.nickname || 'n'}-${idx}`} className="rounded-md border border-border/40 bg-secondary/10 px-3 py-2">
                  <div className="text-[11px] font-semibold text-cyan-400">{idx + 1}. {c?.nickname || 'Ẩn danh'}</div>
                  <p className="mt-1 text-xs leading-relaxed break-words">{c?.text || ''}</p>
                  <div className="mt-1 text-[10px] text-muted-foreground">
                    <Heart className="inline size-2.5" /> {c?.likes || 0}
                  </div>
                </div>
              ))
            )}
          </div>
        </DialogContent>
      </Dialog>
    </div>
  )
}
