import { BrowserRouter, Routes, Route } from 'react-router-dom'
import { ThemeProvider } from './components/ThemeProvider'
import Dashboard from './pages/Dashboard'
import Analyze from './pages/Analyze'

export default function App() {
  return (
    <ThemeProvider defaultTheme="dark" storageKey="tiktok-theme">
      <BrowserRouter>
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/analyze" element={<Analyze />} />
        </Routes>
      </BrowserRouter>
    </ThemeProvider>
  )
}
