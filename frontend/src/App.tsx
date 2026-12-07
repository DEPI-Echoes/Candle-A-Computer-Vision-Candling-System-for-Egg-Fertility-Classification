import React from 'react'
import { MotionConfig } from 'framer-motion'
import { LayoutShell } from './components/LayoutShell'
import { AppProvider, useApp } from './context/AppContext'
import { AnalyticsPage } from './pages/AnalyticsPage'
import { AssistantPage } from './pages/AssistantPage'
import { HistoryPage } from './pages/HistoryPage'
import { ModelDatasetPage } from './pages/ModelDatasetPage'
import { OverviewPage } from './pages/OverviewPage'
import { ScanStudioPage } from './pages/ScanStudioPage'
import { SettingsPage } from './pages/SettingsPage'

const WorkspaceRouter: React.FC = () => {
  const { workspace } = useApp()
  switch (workspace) {
    case 'overview':
      return <OverviewPage />
    case 'scan':
      return <ScanStudioPage />
    case 'assistant':
      return <AssistantPage />
    case 'history':
      return <HistoryPage />
    case 'analytics':
      return <AnalyticsPage />
    case 'model':
      return <ModelDatasetPage />
    case 'settings':
      return <SettingsPage />
    default:
      return <OverviewPage />
  }
}

export function App() {
  return (
    <MotionConfig reducedMotion="user">
      <AppProvider>
        <LayoutShell>
          <WorkspaceRouter />
        </LayoutShell>
      </AppProvider>
    </MotionConfig>
  )
}

export default App
