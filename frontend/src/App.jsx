import React, { useState } from 'react';
import Sidebar from './components/Sidebar';
import DashboardView from './components/DashboardView';
import ModelComparisonView from './components/ModelComparisonView';
import SeverityPredictionView from './components/SeverityPredictionView';
import RoadHazardView from './components/RoadHazardView';
import AcademicReviewView from './components/AcademicReviewView';

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard');

  return (
    <div className="flex h-screen bg-slate-900 text-slate-100 font-sans">
      <Sidebar activeTab={activeTab} setActiveTab={setActiveTab} />
      <main className="flex-1 overflow-y-auto p-8">
        {activeTab === 'dashboard' && <DashboardView />}
        {activeTab === 'comparison' && <ModelComparisonView />}
        {activeTab === 'predict' && <SeverityPredictionView />}
        {activeTab === 'image' && <RoadHazardView />}
        {activeTab === 'academic' && <AcademicReviewView />}
      </main>
    </div>
  );
}
