import React from 'react';
import {
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from 'recharts';
import { Download } from 'lucide-react';
import { PatientInputs, PredictionResult } from '../lib/types';
import { generateAdrTimeline, getOrganSpecificRisks } from '../lib/pharmacovigilance';
import { downloadPdfReport } from '../lib/pdfExport';

interface RiskOverviewTabProps {
  inputs: PatientInputs;
  prediction: PredictionResult | null;
  onPredict: () => void;
}

export const RiskOverviewTab: React.FC<RiskOverviewTabProps> = ({
  inputs,
  prediction,
  onPredict,
}) => {
  const organData = prediction ? getOrganSpecificRisks(prediction.signalScore, inputs) : [];
  const timelineData = prediction ? generateAdrTimeline(prediction.signalScore) : [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <h2 className="text-2xl font-bold text-slate-900">ADR Risk Assessment</h2>
        <button
          type="button"
          onClick={onPredict}
          className="bg-slate-900 hover:bg-slate-800 text-white font-semibold text-sm px-5 py-2.5 rounded-md transition-colors cursor-pointer"
        >
          Predict ADR Risk
        </button>
      </div>

      {!prediction ? (
        <div className="rounded-lg bg-slate-50 border border-slate-200 border-l-4 border-l-slate-900 p-4 text-sm text-slate-700">
          Configure patient clinical, omics, and pharmacogenomic parameters in the left sidebar and
          click <strong>Predict ADR Risk</strong> to compute LightGBM ADR probability, multisystem
          organ attribution, temporal trajectory, and TreeSHAP explanations.
        </div>
      ) : (
        <>
          {/* 1. Summary Metrics */}
          <section className="space-y-3">
            <h3 className="text-lg font-semibold text-slate-900">1. Summary Metrics</h3>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div className="bg-white border border-slate-200 rounded-[10px] p-4">
                <div className="text-xs font-medium text-slate-500 uppercase tracking-wide">
                  ADR Signal (%)
                </div>
                <div className="mt-1 text-2xl font-bold text-slate-900">
                  {prediction.signalPercent}%
                </div>
              </div>
              <div className="bg-white border border-slate-200 rounded-[10px] p-4">
                <div className="text-xs font-medium text-slate-500 uppercase tracking-wide">
                  Risk Classification
                </div>
                <div className="mt-1 text-2xl font-bold text-slate-900">{prediction.riskLabel}</div>
              </div>
              <div className="bg-white border border-slate-200 rounded-[10px] p-4">
                <div className="text-xs font-medium text-slate-500 uppercase tracking-wide">
                  Model Confidence
                </div>
                <div className="mt-1 text-2xl font-bold text-slate-900">{prediction.confLabel}</div>
              </div>
            </div>
          </section>

          <hr className="border-slate-200" />

          {/* 2. Multisystem ADR Risk Attribution */}
          <section className="space-y-3">
            <h3 className="text-lg font-semibold text-slate-900">
              2. Multisystem ADR Risk Attribution
            </h3>
            <div className="bg-white border border-slate-200 rounded-[10px] p-4 h-[380px]">
              <ResponsiveContainer width="100%" height="100%">
                <RadarChart data={organData} cx="50%" cy="50%" outerRadius="75%">
                  <PolarGrid stroke="#e2e8f0" />
                  <PolarAngleAxis dataKey="organ" tick={{ fill: '#1e293b', fontSize: 12 }} />
                  <PolarRadiusAxis
                    angle={30}
                    domain={[0, 1]}
                    tick={{ fill: '#64748b', fontSize: 11 }}
                  />
                  <Radar
                    name="Organ ADR Risk"
                    dataKey="risk"
                    stroke="#0f172a"
                    fill="#2563eb"
                    fillOpacity={0.28}
                    strokeWidth={2}
                  />
                  <Tooltip
                    formatter={(value: number) => [`${(value * 100).toFixed(1)}%`, 'Relative Risk']}
                  />
                </RadarChart>
              </ResponsiveContainer>
            </div>
          </section>

          <hr className="border-slate-200" />

          {/* 3. Temporal Projection of ADR Probability */}
          <section className="space-y-3">
            <h3 className="text-lg font-semibold text-slate-900">
              3. Temporal Projection of ADR Probability
            </h3>
            <div className="bg-white border border-slate-200 rounded-[10px] p-4 h-[380px]">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={timelineData} margin={{ top: 16, right: 24, left: 8, bottom: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis
                    dataKey="day"
                    label={{
                      value: 'Days After Sertraline Initiation',
                      position: 'insideBottom',
                      offset: -12,
                      fill: '#475569',
                      fontSize: 12,
                    }}
                  />
                  <YAxis
                    domain={[0, 1]}
                    label={{
                      value: 'Relative ADR Probability',
                      angle: -90,
                      position: 'insideLeft',
                      fill: '#475569',
                      fontSize: 12,
                    }}
                  />
                  <Tooltip />
                  <Legend verticalAlign="top" height={32} />
                  <Line
                    type="monotone"
                    dataKey="GI"
                    name="GI"
                    stroke="#1d4ed8"
                    strokeWidth={2.5}
                    dot={{ r: 4 }}
                  />
                  <Line
                    type="monotone"
                    dataKey="CNS"
                    name="CNS"
                    stroke="#dc2626"
                    strokeWidth={2.5}
                    dot={{ r: 4 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </section>

          <hr className="border-slate-200" />

          {/* 4. Clinical Interpretation */}
          <section className="space-y-3">
            <h3 className="text-lg font-semibold text-slate-900">4. Clinical Interpretation</h3>
            {prediction.signalScore >= 0.65 ? (
              <div className="rounded-lg bg-red-50 border border-red-200 border-l-4 border-l-red-600 p-4 text-sm text-red-900 font-medium">
                High ADR risk. Enhanced monitoring and dose reassessment recommended.
              </div>
            ) : prediction.signalScore >= 0.4 ? (
              <div className="rounded-lg bg-amber-50 border border-amber-200 border-l-4 border-l-amber-600 p-4 text-sm text-amber-900 font-medium">
                Moderate ADR risk. Close monitoring during initiation advised.
              </div>
            ) : (
              <div className="rounded-lg bg-emerald-50 border border-emerald-200 border-l-4 border-l-emerald-600 p-4 text-sm text-emerald-900 font-medium">
                Low ADR risk. Standard clinical monitoring likely sufficient.
              </div>
            )}
          </section>

          <hr className="border-slate-200" />

          {/* 5. Export Report */}
          <section className="space-y-3">
            <h3 className="text-lg font-semibold text-slate-900">5. Export Report</h3>
            <button
              type="button"
              onClick={() => downloadPdfReport(inputs, prediction)}
              className="inline-flex items-center gap-2 bg-slate-900 hover:bg-slate-800 text-white font-semibold text-sm px-4 py-2.5 rounded-md transition-colors cursor-pointer"
            >
              <Download className="w-4 h-4" />
              <span>Download PDF Report</span>
            </button>
            <p className="text-xs text-slate-500">
              Confidence reflects the distance of the predicted score from the decision threshold
              (0.5).
            </p>
          </section>
        </>
      )}
    </div>
  );
};
