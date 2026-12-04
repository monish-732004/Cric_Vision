import { useState } from 'react';
import { Routes, Route, Navigate, useLocation } from 'react-router-dom';
import { motion } from 'framer-motion';
import Sidebar from './components/layout/Sidebar';
import TopBar from './components/layout/TopBar';
import Dashboard from './pages/Dashboard';
import ShotAnalysis from './pages/ShotAnalysis';
import BowlingAnalysis from './pages/BowlingAnalysis';
import CoachingStudio from './pages/CoachingStudio';
import ProgressionTracker from './pages/ProgressionTracker';
import DatasetExplorer from './pages/DatasetExplorer';
import AlgorithmComparison from './pages/AlgorithmComparison';
import Settings from './pages/Settings';

export default function App() {
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const { pathname } = useLocation();

  return (
    <div className="flex h-screen bg-bg overflow-hidden">
      <Sidebar collapsed={sidebarCollapsed} onToggle={() => setSidebarCollapsed(c => !c)} />
      <div className="flex-1 flex flex-col min-w-0">
        <TopBar />
        <motion.main
          key={pathname}
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.2 }}
          className="flex-1 overflow-hidden flex flex-col"
        >
          <Routes>
            <Route path="/" element={<Navigate to="/dashboard" replace />} />
            <Route path="/dashboard" element={<Dashboard />} />
            <Route path="/shot-analysis" element={<ShotAnalysis />} />
            <Route path="/bowling-analysis" element={<BowlingAnalysis />} />
            <Route path="/coaching-studio" element={<CoachingStudio />} />
            <Route path="/progression-tracker" element={<ProgressionTracker />} />
            <Route path="/dataset-explorer" element={<DatasetExplorer />} />
            <Route path="/algorithm-comparison" element={<AlgorithmComparison />} />
            <Route path="/settings" element={<Settings />} />
            <Route path="*" element={<Navigate to="/dashboard" replace />} />
          </Routes>
        </motion.main>
      </div>
    </div>
  );
}
