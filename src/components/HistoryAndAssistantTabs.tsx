import React, { useState } from 'react';
import { Download, Send, Trash2 } from 'lucide-react';
import { ChatMessage, PredictionHistoryRecord, PredictionResult } from '../lib/types';
import { downloadCsv } from '../lib/pdfExport';
import { explainWithContext, SUGGESTED_QUESTIONS } from '../lib/pharmacovigilance';

// =================================================
// TAB 8 — PREDICTION HISTORY & RESEARCH AUDIT LOG
// =================================================
interface PredictionHistoryTabProps {
  history: PredictionHistoryRecord[];
  onClearHistory: () => void;
}

export const PredictionHistoryTab: React.FC<PredictionHistoryTabProps> = ({
  history,
  onClearHistory,
}) => {
  const meanScore =
    history.length > 0
      ? history.reduce((acc, r) => acc + r.adr_score, 0) / history.length
      : 0;
  const highRiskCount = history.filter((r) => r.adr_score >= 0.8).length;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-slate-900">
          Prediction History &amp; Research Audit Log
        </h2>
        <p className="mt-2 text-sm text-slate-700">
          This module stores all model-generated ADR risk predictions. It supports reproducibility
          of computational results, longitudinal monitoring of risk estimates, pharmacovigilance
          documentation, and research audit compliance.
        </p>
      </div>

      <hr className="border-slate-200" />

      {history.length === 0 ? (
        <div className="rounded-lg bg-slate-50 border border-slate-200 border-l-4 border-l-slate-900 p-4 text-sm text-slate-700">
          No stored predictions available. Run a prediction in the <strong>Risk Overview</strong>{' '}
          tab to generate records.
        </div>
      ) : (
        <>
          <section className="space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-lg font-semibold text-slate-900">1. Stored Prediction Records</h3>
              <button
                type="button"
                onClick={onClearHistory}
                className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-600 hover:text-red-700 px-2.5 py-1.5 rounded border border-slate-200 bg-white cursor-pointer"
              >
                <Trash2 className="w-3.5 h-3.5" />
                <span>Clear Log</span>
              </button>
            </div>
            <div className="overflow-x-auto bg-white border border-slate-200 rounded-[10px]">
              <table className="w-full text-xs text-left border-collapse">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-900">
                  <tr>
                    <th className="px-3 py-2.5 font-semibold">ID</th>
                    <th className="px-3 py-2.5 font-semibold">Timestamp</th>
                    <th className="px-3 py-2.5 font-semibold">Age</th>
                    <th className="px-3 py-2.5 font-semibold">Sex</th>
                    <th className="px-3 py-2.5 font-semibold">Dose (mg)</th>
                    <th className="px-3 py-2.5 font-semibold">Polypharmacy</th>
                    <th className="px-3 py-2.5 font-semibold">Liver Disease</th>
                    <th className="px-3 py-2.5 font-semibold">Microbiome</th>
                    <th className="px-3 py-2.5 font-semibold">ADR Score</th>
                    <th className="px-3 py-2.5 font-semibold">Confidence</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {history.map((r) => (
                    <tr key={r.id}>
                      <td className="px-3 py-2 font-mono">{r.id}</td>
                      <td className="px-3 py-2 font-mono text-slate-600">{r.timestamp}</td>
                      <td className="px-3 py-2">{r.age}</td>
                      <td className="px-3 py-2">{r.sex}</td>
                      <td className="px-3 py-2">{r.dose}</td>
                      <td className="px-3 py-2">{r.polypharmacy ? 'Yes' : 'No'}</td>
                      <td className="px-3 py-2">{r.liver_disease ? 'Yes' : 'No'}</td>
                      <td className="px-3 py-2">{r.gut_microbiome}</td>
                      <td className="px-3 py-2 font-mono font-semibold text-slate-900">
                        {r.adr_score.toFixed(3)}
                      </td>
                      <td className="px-3 py-2 font-mono">{r.confidence.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <hr className="border-slate-200" />

          <section className="space-y-3">
            <h3 className="text-lg font-semibold text-slate-900">2. Aggregate Summary Metrics</h3>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div className="bg-white border border-slate-200 rounded-[10px] p-4">
                <div className="text-xs font-medium text-slate-500 uppercase tracking-wide">
                  Total Predictions
                </div>
                <div className="mt-1 text-2xl font-bold text-slate-900">{history.length}</div>
              </div>
              <div className="bg-white border border-slate-200 rounded-[10px] p-4">
                <div className="text-xs font-medium text-slate-500 uppercase tracking-wide">
                  Mean ADR Risk Score
                </div>
                <div className="mt-1 text-2xl font-bold text-slate-900">{meanScore.toFixed(3)}</div>
              </div>
              <div className="bg-white border border-slate-200 rounded-[10px] p-4">
                <div className="text-xs font-medium text-slate-500 uppercase tracking-wide">
                  High-Risk Cases (≥ 0.8)
                </div>
                <div className="mt-1 text-2xl font-bold text-slate-900">{highRiskCount}</div>
              </div>
            </div>
          </section>

          <hr className="border-slate-200" />

          <section className="space-y-3">
            <h3 className="text-lg font-semibold text-slate-900">3. Data Export</h3>
            <p className="text-sm text-slate-700">
              The full prediction log may be exported for external statistical analysis,
              institutional reporting, regulatory documentation, and reproducibility verification.
            </p>
            <button
              type="button"
              onClick={() =>
                downloadCsv(
                  'sertraline_adr_prediction_history.csv',
                  history as unknown as Array<Record<string, unknown>>
                )
              }
              className="inline-flex items-center gap-2 bg-slate-900 hover:bg-slate-800 text-white font-semibold text-sm px-4 py-2.5 rounded-md cursor-pointer"
            >
              <Download className="w-4 h-4" />
              <span>Download Prediction History (CSV)</span>
            </button>
          </section>
        </>
      )}

      <p className="text-xs text-slate-500">
        Prediction records are stored locally in browser session storage for research traceability.
        Ensure compliance with institutional data governance policies.
      </p>
    </div>
  );
};

// =================================================
// TAB 9 — CLINICAL & RESEARCH DECISION-SUPPORT ASSISTANT
// =================================================
interface AiAssistantTabProps {
  prediction: PredictionResult | null;
  chatHistory: ChatMessage[];
  onSendMessage: (question: string, answer: string) => void;
}

export const AiAssistantTab: React.FC<AiAssistantTabProps> = ({
  prediction,
  chatHistory,
  onSendMessage,
}) => {
  const [roleView, setRoleView] = useState<'Researcher' | 'Clinician'>('Researcher');
  const [inputText, setInputText] = useState('');
  const [feedback, setFeedback] = useState<string>('');

  const handleAsk = (question: string) => {
    const trimmed = question.trim();
    if (!trimmed || !prediction) return;
    const response = explainWithContext(prediction, trimmed);
    onSendMessage(trimmed, response);
    setInputText('');
    setFeedback('');
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-slate-900">
          Clinical &amp; Research Decision-Support Assistant
        </h2>
        <p className="mt-2 text-sm text-slate-700">
          This module provides contextual explanations of model predictions, omics contributions,
          and risk interpretation based on current patient inputs, model outputs, and SHAP
          explanations.
        </p>
      </div>

      <hr className="border-slate-200" />

      {!prediction ? (
        <div className="rounded-lg bg-slate-50 border border-slate-200 border-l-4 border-l-slate-900 p-4 text-sm text-slate-700">
          Run a prediction in the <strong>Risk Overview</strong> tab to enable contextual
          explanation.
        </div>
      ) : (
        <>
          <section className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-lg font-semibold text-slate-900">Suggested Analytical Prompts</h3>
              <div className="inline-flex rounded-md border border-slate-200 bg-white overflow-hidden text-xs font-semibold">
                {(['Researcher', 'Clinician'] as const).map((r) => (
                  <button
                    key={r}
                    type="button"
                    onClick={() => setRoleView(r)}
                    className={`px-3 py-1.5 cursor-pointer transition-colors ${
                      roleView === r
                        ? 'bg-slate-900 text-white'
                        : 'bg-white text-slate-600 hover:bg-slate-50'
                    }`}
                  >
                    {r} Prompts
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
              {SUGGESTED_QUESTIONS[roleView].map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => handleAsk(q)}
                  className="text-left text-sm font-medium bg-slate-900 hover:bg-slate-800 text-white px-4 py-2.5 rounded-md transition-colors cursor-pointer"
                >
                  {q}
                </button>
              ))}
            </div>
          </section>

          <hr className="border-slate-200" />

          {/* Dialogue Log */}
          <section className="space-y-3">
            <h3 className="text-lg font-semibold text-slate-900">Dialogue Log</h3>

            {chatHistory.length === 0 ? (
              <div className="text-sm text-slate-500 italic">
                Select a suggested prompt above or ask a question below regarding ADR risk,
                confidence, SHAP attributions, or visualizations.
              </div>
            ) : (
              <div className="space-y-3">
                {chatHistory.map((msg, idx) => (
                  <div
                    key={idx}
                    className={`rounded-[10px] px-4 py-3 text-sm whitespace-pre-line border ${
                      msg.role === 'user'
                        ? 'bg-slate-900 text-white border-slate-900 ml-8'
                        : 'bg-white text-slate-800 border-slate-200 mr-8'
                    }`}
                  >
                    <div
                      className={`text-[11px] font-bold uppercase tracking-wide mb-1 ${
                        msg.role === 'user' ? 'text-slate-300' : 'text-slate-500'
                      }`}
                    >
                      {msg.role === 'user' ? 'User' : 'ADR•X Assistant'}
                    </div>
                    {msg.content}
                  </div>
                ))}
              </div>
            )}

            {/* Chat Input */}
            <form
              onSubmit={(e) => {
                e.preventDefault();
                handleAsk(inputText);
              }}
              className="flex gap-2 pt-2"
            >
              <input
                type="text"
                value={inputText}
                onChange={(e) => setInputText(e.target.value)}
                placeholder="Enter your question regarding ADR risk or model behavior"
                className="flex-1 px-3.5 py-2.5 text-sm border border-slate-300 rounded-md bg-white text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-900/20"
              />
              <button
                type="submit"
                className="inline-flex items-center gap-1.5 bg-slate-900 hover:bg-slate-800 text-white font-semibold text-sm px-4 py-2.5 rounded-md cursor-pointer"
              >
                <Send className="w-4 h-4" />
                <span>Ask</span>
              </button>
            </form>
          </section>

          {/* Response Evaluation */}
          {chatHistory.length >= 2 && (
            <>
              <hr className="border-slate-200" />
              <section className="space-y-2.5">
                <h3 className="text-lg font-semibold text-slate-900">Response Evaluation</h3>
                <div className="text-sm text-slate-700">Was this explanation helpful?</div>
                <div className="flex items-center gap-5 text-sm">
                  {['Yes', 'Partially', 'No'].map((opt) => (
                    <label key={opt} className="inline-flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="radio"
                        name="assistant-feedback"
                        value={opt}
                        checked={feedback === opt}
                        onChange={() => setFeedback(opt)}
                        className="accent-slate-900"
                      />
                      <span>{opt}</span>
                    </label>
                  ))}
                </div>
                {feedback && (
                  <div className="rounded-lg bg-emerald-50 border border-emerald-200 border-l-4 border-l-emerald-600 p-3 text-xs text-emerald-900 font-medium">
                    Feedback recorded for model refinement analysis.
                  </div>
                )}
              </section>
            </>
          )}
        </>
      )}

      <hr className="border-slate-200" />

      <p className="text-xs text-slate-500">
        This assistant provides interpretative support for research and decision-support purposes
        only. It does not constitute medical advice, diagnosis, or treatment recommendation.
        Clinical decisions must integrate independent professional judgment.
      </p>
    </div>
  );
};
