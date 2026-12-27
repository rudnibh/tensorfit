import { BrowserRouter, Route, Routes } from 'react-router-dom'
import { Layout } from './components/Layout'
import { OverviewPage } from './pages/OverviewPage'
import { BenchmarkLabPage } from './pages/BenchmarkLabPage'
import { AlignmentExplorerPage } from './pages/AlignmentExplorerPage'
import { ModelAnalyzerPage } from './pages/ModelAnalyzerPage'
import { OptimizerPage } from './pages/OptimizerPage'
import { PredictorLabPage } from './pages/PredictorLabPage'
import { ResearchWorkspacePage } from './pages/ResearchWorkspacePage'
import { SystemInfoPage } from './pages/SystemInfoPage'

export function App() {
  return (
    <BrowserRouter>
      <Layout>
        <Routes>
          <Route path="/" element={<OverviewPage />} />
          <Route path="/benchmarks" element={<BenchmarkLabPage />} />
          <Route path="/alignment" element={<AlignmentExplorerPage />} />
          <Route path="/models" element={<ModelAnalyzerPage />} />
          <Route path="/optimizer" element={<OptimizerPage />} />
          <Route path="/predictor" element={<PredictorLabPage />} />
          <Route path="/workspace" element={<ResearchWorkspacePage />} />
          <Route path="/system" element={<SystemInfoPage />} />
        </Routes>
      </Layout>
    </BrowserRouter>
  )
}

export default App
