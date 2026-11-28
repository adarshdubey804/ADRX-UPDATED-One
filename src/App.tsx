import React, { useState } from 'react';
import { Menu } from 'lucide-react';
import { Sidebar } from './components/Sidebar';
import { RiskOverviewTab } from './components/RiskOverviewTab';
import { AdrEvidenceTab, GenomicsTab, OmicsFeaturesTab } from './components/ClinicalContextTabs';
import {
  BackgroundTab,
  ModelExplanationTab,
  PerformanceShapTab,
} from './components/ExplainabilityAndResearchTabs';
import { AiAssistantTab, PredictionHistoryTab } from './components/HistoryAndAssistantTabs';
import {
  buildFeatureVector,
  computeTreeShap,
  predictLgbm,
  shapToNaturalLanguage,
} from './lib/lgbmEngine';
import {
  explainPercentageRisk,
  getConfidenceInfo,
  getRiskCategory,
  summarizeClinicalRiskFactors,
} from './lib/pharmacovigilance';
import {
  clearPredictionHistory,
  loadPredictionHistory,
  savePredictionRecord,
} from './lib/historyStore';
import {
  ChatMessage,
  PatientInputs,
  PredictionHistoryRecord,
  PredictionResult,
  TabId,
} from './lib/types';

const DEFAULT_INPUTS: PatientInputs = {
  age: 35,
  sex: 'Female',
  weight: 60,
  dose: 50,
  polypharmacy: false,
  concomitantDrugCount: 1,
  liverDisease: false,
  sertProtein: 'Normal',
  pGpActivity: 'Normal',
  gutMicrobiome: 'Healthy',
  epigeneticSilencing: 0.3,
  neuroinflammation: 0.0,
  oxidativeStress: 0.0,
  bbbIntegrity: 0.0,
  cytokineActivity: 0.0,
  cyp2c19Status: 'Normal',
  cyp2d6Status: 'Normal',
  sertExpression: 'Normal',
};

const TABS: Array<{ id: TabId; label: string }> = [
  { id: 'risk-overview', label: 'Risk Overview' },
  { id: 'genomics', label: 'Genomics' },
  { id: 'omics-features', label: 'Omics Features' },
  { id: 'adr-evidence', label: 'ADR Evidence' },
  { id: 'performance-shap', label: 'Performance & SHAP' },
  { id: 'model-explanation', label: 'Model Explanation' },
  { id: 'background', label: 'Background' },
  { id: 'prediction-history', label: 'Prediction History' },
  { id: 'ai-assistant', label: 'AI Clinical Assistant' },
];

export default function App() {
  const [inputs, setInputs] = useState<PatientInputs>(DEFAULT_INPUTS);
  const [showRawValues, setShowRawValues] = useState(false);
  const [activeTab, setActiveTab] = useState<TabId>('risk-overview');
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);
  const [history, setHistory] = useState<PredictionHistoryRecord[]>(() => loadPredictionHistory());
  const [chatHistory, setChatHistory] = useState<ChatMessage[]>([]);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);

  const handlePredict = () => {
    const { vector, featureMap } = buildFeatureVector(inputs);
    const { rawLogOdds, probability: baseProb } = predictLgbm(vector);
    const { expectedValue, contributions } = computeTreeShap(vector);
    const explanations = shapToNaturalLanguage(contributions, 6);

    const reasons = summarizeClinicalRiskFactors(inputs);
    const signalScore = baseProb;
    const signalPercent = Number((signalScore * 100).toFixed(1));
    const { label: riskLabel, tone: riskTone } = getRiskCategory(signalScore);
    const { label: confLabel, value: confidenceValue } = getConfidenceInfo(signalScore);

    const result: PredictionResult = {
      baseProb,
      rawLogOdds,
      expectedValue,
      signalScore,
      signalPercent,
      riskLabel,
      riskTone,
      confLabel,
      confidenceValue,
      riskReasons: reasons,
      shapContributions: contributions,
      explanations,
      featureVector: featureMap,
    };

    setPrediction(result);
    const updatedHistory = savePredictionRecord(inputs, result);
    setHistory(updatedHistory);
  };

  const handleSendChat = (question: string, answer: string) => {
    setChatHistory((prev) => [
      ...prev,
      { role: 'user', content: question },
      { role: 'assistant', content: answer },
    ]);
  };

  const nowStamp = new Date().toISOString().replace('T', ' ').slice(0, 16);

  return (
    <div className="min-h-screen flex bg-[#f6f8fb] text-[#1e293b]">
      <Sidebar
        inputs={inputs}
        onChange={setInputs}
        showRawValues={showRawValues}
        onToggleRawValues={setShowRawValues}
        mobileOpen={mobileSidebarOpen}
        onCloseMobile={() => setMobileSidebarOpen(false)}
      />

      <main className="flex-1 min-w-0">
        <div className="max-w-[1150px] mx-auto px-4 sm:px-8 py-8">
          {/* Mobile sidebar button */}
          <div className="lg:hidden mb-4">
            <button
              type="button"
              onClick={() => setMobileSidebarOpen(true)}
              className="inline-flex items-center gap-2 px-3.5 py-2 rounded-md bg-white border border-slate-200 text-sm font-semibold text-slate-900 shadow-xs cursor-pointer"
            >
              <Menu className="w-4 h-4" />
              <span>Patient &amp; Omics Inputs</span>
            </button>
          </div>

          {/* Hero Header (exact port of .research-header-strong) */}
          <header className="research-header-strong">
            <div className="research-main-title">ADR•X</div>
            <div className="research-project-title">Sertraline Signal Explorer</div>
            <div className="research-context-line">
              AI-Driven Multi-Omics Framework for Adverse Drug Reaction Prediction
            </div>
          </header>

          {/* Top notices matching src/app.py */}
          <div className="space-y-4 mb-6">
            <div className="rounded-lg bg-amber-50 border border-amber-200 border-l-4 border-l-slate-900 p-4 text-sm text-amber-950">
              <div className="font-bold">⚠️ RESEARCH &amp; ACADEMIC USE ONLY</div>
              <div className="mt-0.5">This tool does NOT replace clinical judgment.</div>
            </div>

            <div className="rounded-lg bg-blue-50/70 border border-blue-200 border-l-4 border-l-slate-900 p-4 text-sm text-slate-800 space-y-2">
              <div className="font-bold text-slate-900">How to use this tool</div>
              <ol className="list-decimal pl-5 space-y-1">
                <li>
                  Enter patient details in the <strong>left sidebar</strong>
                </li>
                <li>
                  (Optional) Adjust <strong>omics &amp; pharmacogenomic inputs</strong>
                </li>
                <li>
                  Click <strong>Predict ADR Risk</strong>
                </li>
                <li>
                  Review: Overall ADR signal, Organ-specific risk radar, and Biological &amp;
                  pharmacogenomic explanations
                </li>
              </ol>
              <div className="text-xs text-slate-600">
                This tool is for <strong>research &amp; decision support</strong>, not diagnosis.
              </div>
            </div>

            {prediction ? (
              <div className="rounded-lg bg-white border border-slate-200 border-l-4 border-l-slate-900 p-4 text-sm text-slate-800 space-y-1.5">
                <div className="font-bold text-slate-900">
                  What does {prediction.signalPercent}% mean?
                </div>
                <p>{explainPercentageRisk(prediction.signalPercent)}</p>
                <p className="text-xs text-slate-600">
                  This percentage reflects <strong>relative ADR signal strength</strong>, not a
                  guarantee that side effects will occur.
                </p>
              </div>
            ) : (
              <div className="rounded-lg bg-white border border-slate-200 border-l-4 border-l-slate-900 p-4 text-sm text-slate-700">
                Click <strong>Predict ADR Risk</strong> to generate a percentage-based explanation.
              </div>
            )}

            {/* Risk Evaluation Summary */}
            <div className="bg-white border border-slate-200 rounded-[10px] p-4 space-y-2">
              <h3 className="text-base font-bold text-slate-900">Risk Evaluation Summary</h3>
              {prediction ? (
                <div className="text-sm text-slate-700 space-y-2">
                  <div>
                    <strong className="text-slate-900">ADR Signal Score:</strong>{' '}
                    <span className="font-mono font-semibold text-slate-900">
                      {prediction.signalScore.toFixed(3)}
                    </span>{' '}
                    <span className="text-xs text-slate-500">
                      (Higher score = stronger pharmacovigilance signal)
                    </span>
                  </div>
                  {prediction.riskReasons.length > 0 && (
                    <div>
                      <div className="font-semibold text-slate-900 mb-1">
                        Key Contributors to This Risk
                      </div>
                      <ul className="space-y-0.5 text-sm">
                        {prediction.riskReasons.map((r, i) => (
                          <li key={i}>• {r}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              ) : (
                <p className="text-sm text-slate-600">
                  Click <strong>Predict ADR Risk</strong> below to generate a prediction.
                </p>
              )}
            </div>
          </div>

          {/* Journal-Style Underline Tabs */}
          <nav
            aria-label="Analysis Modules"
            className="flex items-center gap-1 overflow-x-auto border-b border-slate-200 mb-6"
          >
            {TABS.map((tab) => {
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`whitespace-nowrap px-4 py-2.5 text-sm font-semibold border-b-[3px] transition-colors cursor-pointer ${
                    isActive
                      ? 'border-slate-900 text-slate-900'
                      : 'border-transparent text-slate-500 hover:text-slate-800'
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </nav>

          {/* Active Tab Panel */}
          <section className="min-h-[420px]">
            {activeTab === 'risk-overview' && (
              <RiskOverviewTab
                inputs={inputs}
                prediction={prediction}
                onPredict={handlePredict}
              />
            )}
            {activeTab === 'genomics' && <GenomicsTab />}
            {activeTab === 'omics-features' && (
              <OmicsFeaturesTab showRawValues={showRawValues} />
            )}
            {activeTab === 'adr-evidence' && <AdrEvidenceTab prediction={prediction} />}
            {activeTab === 'performance-shap' && <PerformanceShapTab prediction={prediction} />}
            {activeTab === 'model-explanation' && <ModelExplanationTab />}
            {activeTab === 'background' && <BackgroundTab />}
            {activeTab === 'prediction-history' && (
              <PredictionHistoryTab
                history={history}
                onClearHistory={() => setHistory(clearPredictionHistory())}
              />
            )}
            {activeTab === 'ai-assistant' && (
              <AiAssistantTab
                prediction={prediction}
                chatHistory={chatHistory}
                onSendMessage={handleSendChat}
              />
            )}
          </section>

          {/* Research Footer (exact port from src/app.py lines 2190–2220) */}
          <footer className="research-footer">
            <div className="footer-title">Sertraline ADR Prediction Framework v2.0</div>
            <div className="footer-description">
              AI-driven multi-omics pharmacovigilance research platform integrating FAERS signal
              detection, molecular descriptors, protein interaction networks, and systems-level
              biomarkers.
            </div>
            <div className="footer-authors">
              Developed by <strong>Adarsh Dheeraj Dubey</strong> &amp;{' '}
              <strong>Ranjana Mangesh Parab</strong>
              <br />
              M.Sc. Bioinformatics Research Project
            </div>
            <div className="footer-disclaimer">
              This system is intended for academic research and decision-support exploration only.
              It does not constitute medical advice, diagnosis, or therapeutic recommendation.
              Clinical decisions must be independently validated by qualified healthcare
              professionals.
            </div>
            <div className="footer-meta">Last Updated: {nowStamp} UTC</div>
          </footer>
        </div>
      </main>
    </div>
  );
}
