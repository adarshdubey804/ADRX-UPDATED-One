import React from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  EXPECTED_FEATURES,
  MODEL_VERSION,
  TRAINING_REPORT,
  TREE_COUNT,
} from '../lib/lgbmEngine';
import { GLOBAL_FEATURE_IMPORTANCE } from '../lib/pharmacovigilance';
import { PredictionResult } from '../lib/types';

// =================================================
// TAB 5 — MODEL VALIDATION & EXPLAINABILITY (SHAP)
// =================================================
export const PerformanceShapTab: React.FC<{ prediction: PredictionResult | null }> = ({
  prediction,
}) => {
  const { audit, crossValidation, validation } = TRAINING_REPORT;
  const primary = validation.primary;
  const baseline = validation.baseline;
  const optMetrics = primary.metricsAtOptimal;
  const aucGain = primary.auc - validation.previousLegacyAuc;

  const rocPlotData = primary.rocPoints.map((pt) => ({
    fpr: pt.fpr,
    tpr: pt.tpr,
    baseline: pt.fpr,
  }));

  // Local TreeSHAP plots (computed only when a patient prediction is available)
  const topShap = prediction ? prediction.shapContributions.slice(0, 12) : [];
  const shapBarData = topShap.map((c) => ({
    feature: c.feature,
    absShap: Number(Math.abs(c.shapValue).toFixed(5)),
    shapValue: Number(c.shapValue.toFixed(5)),
    value: Number(c.value.toFixed(3)),
  }));

  let running = prediction ? prediction.expectedValue : 0;
  const waterfallData = topShap.slice(0, 8).map((c) => {
    const start = running;
    const end = running + c.shapValue;
    running = end;
    return {
      feature: `${c.feature} (${Number.isInteger(c.value) ? c.value : c.value.toFixed(2)})`,
      shapValue: Number(c.shapValue.toFixed(5)),
      cumulative: Number(end.toFixed(4)),
      start: Number(start.toFixed(4)),
    };
  });

  return (
    <div className="space-y-6">
      <h2 className="text-2xl font-bold text-slate-900">Model Validation &amp; Explainability</h2>

      {/* 1. Dataset Cleaning & Leakage Prevention Audit */}
      <section className="space-y-4">
        <h3 className="text-lg font-semibold text-slate-900">
          1. Dataset Cleaning &amp; Leakage Prevention Audit
        </h3>
        <p className="text-sm text-slate-700 leading-relaxed">
          Source: <strong className="text-slate-900">{TRAINING_REPORT.dataSource}</strong>. Raw
          spontaneous reports were deduplicated, restricted to Primary-Suspect sertraline cases,
          filtered for non-pharmacological confounders, and stripped of post-outcome disproportionality
          leakage and zero-variance columns before training.
        </p>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <div className="bg-white border border-slate-200 rounded-[10px] p-3.5">
            <div className="text-xs font-medium text-slate-500 uppercase tracking-wide">
              Raw FAERS Fetched
            </div>
            <div className="mt-1 text-xl font-bold text-slate-900 font-mono">
              {audit.rawFetched.toLocaleString()}
            </div>
            <div className="text-xs text-slate-500 mt-0.5">Multi-year 2015–2026</div>
          </div>
          <div className="bg-white border border-slate-200 rounded-[10px] p-3.5">
            <div className="text-xs font-medium text-slate-500 uppercase tracking-wide">
              Clean Adult PS Cohort
            </div>
            <div className="mt-1 text-xl font-bold text-slate-900 font-mono">
              {audit.cleanSampleCount.toLocaleString()}
            </div>
            <div className="text-xs text-slate-500 mt-0.5">
              {audit.seriousCount} serious / {audit.nonSeriousCount} non-serious
            </div>
          </div>
          <div className="bg-white border border-slate-200 rounded-[10px] p-3.5">
            <div className="text-xs font-medium text-slate-500 uppercase tracking-wide">
              Noise &amp; Confounders Dropped
            </div>
            <div className="mt-1 text-xl font-bold text-slate-900 font-mono">
              {(
                audit.nonPrimarySuspectDropped +
                audit.confoundingNonAdrDropped +
                audit.pediatricOrInvalidAgeDropped +
                audit.unknownSexDropped
              ).toLocaleString()}
            </div>
            <div className="text-xs text-slate-500 mt-0.5">
              {audit.nonPrimarySuspectDropped.toLocaleString()} non-PS, {audit.confoundingNonAdrDropped} confounders
            </div>
          </div>
          <div className="bg-white border border-slate-200 rounded-[10px] p-3.5">
            <div className="text-xs font-medium text-slate-500 uppercase tracking-wide">
              Feature Hygiene
            </div>
            <div className="mt-1 text-xl font-bold text-slate-900 font-mono">
              {audit.activeFeatureCount} active
            </div>
            <div className="text-xs text-slate-500 mt-0.5">
              {audit.constantFeaturesPruned} constant + {audit.leakyFeaturesExcluded.length} leaky removed
            </div>
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-[10px] p-4 text-xs text-slate-700 grid grid-cols-1 md:grid-cols-2 gap-3">
          <ul className="list-disc pl-4 space-y-1">
            <li>
              <strong>Primary-Suspect Filter:</strong> Excluded {audit.nonPrimarySuspectDropped.toLocaleString()} incidental concomitant sertraline reports.
            </li>
            <li>
              <strong>Confounder Filtering:</strong> Excluded {audit.confoundingNonAdrDropped} non-ADR reports (overdose, suicide, product quality, off-label, pregnancy exposure, medication error) and {audit.pediatricOrInvalidAgeDropped} pediatric/invalid-age records.
            </li>
            <li>
              <strong>Covariate Imputation (Leakage-Free):</strong> Direct dose extracted for {audit.directDoseExtracted} cases ({audit.doseImputed} imputed from covariates); weight observed in {audit.weightObserved} cases ({audit.weightImputed} sex-stratified winsorized imputation).
            </li>
          </ul>
          <ul className="list-disc pl-4 space-y-1">
            <li>
              <strong>Leakage Exclusion:</strong> Explicitly dropped{' '}
              <code className="px-1 py-0.5 rounded bg-slate-100 font-mono text-slate-900">
                {audit.leakyFeaturesExcluded.join(', ')}
              </code>
              .
            </li>
            <li>
              <strong>Zero-Variance Pruning:</strong> Removed {audit.constantFeaturesPruned} constant single-drug RDKit/PPI columns that previously diluted tree splits.
            </li>
            <li>
              <strong>Biological Monotonicity:</strong> Native LightGBM monotone constraints enforced ({audit.monotoneConstraintsEnforced ? 'Enabled' : 'Disabled'}) across clinical &amp; omics risk factors.
            </li>
          </ul>
        </div>
      </section>

      <hr className="border-slate-200" />

      {/* 2. Model Performance (Held-Out Validation & 5-Fold CV) */}
      <section className="space-y-4">
        <h3 className="text-lg font-semibold text-slate-900">
          2. Model Validation Performance (Held-Out &amp; {crossValidation.folds}-Fold Stratified CV)
        </h3>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <div className="bg-white border border-slate-200 rounded-[10px] p-3.5">
            <div className="text-xs font-medium text-slate-500 uppercase tracking-wide">
              Held-Out AUC-ROC
            </div>
            <div className="mt-1 text-xl font-bold text-slate-900 font-mono">
              {primary.auc.toFixed(3)}
            </div>
            <div className="text-xs text-emerald-700 font-medium mt-0.5">
              +{aucGain.toFixed(3)} vs legacy ({validation.previousLegacyAuc.toFixed(3)})
            </div>
          </div>
          <div className="bg-white border border-slate-200 rounded-[10px] p-3.5">
            <div className="text-xs font-medium text-slate-500 uppercase tracking-wide">
              {crossValidation.folds}-Fold CV AUC
            </div>
            <div className="mt-1 text-xl font-bold text-slate-900 font-mono">
              {crossValidation.aucMean.toFixed(3)} ± {crossValidation.aucStd.toFixed(3)}
            </div>
            <div className="text-xs text-slate-500 mt-0.5">
              PR-AUC: {crossValidation.prAucMean.toFixed(3)}
            </div>
          </div>
          <div className="bg-white border border-slate-200 rounded-[10px] p-3.5">
            <div className="text-xs font-medium text-slate-500 uppercase tracking-wide">
              Held-Out PR-AUC / F1
            </div>
            <div className="mt-1 text-xl font-bold text-slate-900 font-mono">
              {primary.prAuc.toFixed(3)} / {optMetrics.f1.toFixed(3)}
            </div>
            <div className="text-xs text-slate-500 mt-0.5">
              Precision: {(optMetrics.precision * 100).toFixed(1)}%
            </div>
          </div>
          <div className="bg-white border border-slate-200 rounded-[10px] p-3.5">
            <div className="text-xs font-medium text-slate-500 uppercase tracking-wide">
              Sens / Spec / Brier
            </div>
            <div className="mt-1 text-xl font-bold text-slate-900 font-mono">
              {(optMetrics.sensitivity * 100).toFixed(1)}% / {(optMetrics.specificity * 100).toFixed(1)}%
            </div>
            <div className="text-xs text-slate-500 mt-0.5">
              Brier Score: {optMetrics.brierScore.toFixed(3)}
            </div>
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-[10px] p-4 h-[380px]">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={rocPlotData} margin={{ top: 16, right: 24, left: 8, bottom: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis
                dataKey="fpr"
                type="number"
                domain={[0, 1]}
                label={{
                  value: 'False Positive Rate',
                  position: 'insideBottom',
                  offset: -12,
                  fill: '#475569',
                  fontSize: 12,
                }}
              />
              <YAxis
                domain={[0, 1]}
                label={{
                  value: 'True Positive Rate',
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
                dataKey="tpr"
                name={`LightGBM v2.0 Monotone (AUC = ${primary.auc.toFixed(3)})`}
                stroke="#0f172a"
                strokeWidth={3}
                dot={false}
              />
              <Line
                type="linear"
                dataKey="baseline"
                name="Random Classifier (AUC = 0.500)"
                stroke="#94a3b8"
                strokeDasharray="6 4"
                strokeWidth={1.5}
                dot={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="space-y-2">
            <div className="text-sm font-semibold text-slate-900">
              Confusion Matrix (Optimal Youden-J Threshold = {optMetrics.threshold.toFixed(2)}, N ={' '}
              {audit.valSize})
            </div>
            <div className="overflow-x-auto bg-white border border-slate-200 rounded-[10px]">
              <table className="w-full text-sm text-left border-collapse">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-900">
                  <tr>
                    <th className="px-4 py-2.5 font-semibold" />
                    <th className="px-4 py-2.5 font-semibold">Predicted: Non-Serious</th>
                    <th className="px-4 py-2.5 font-semibold">Predicted: Serious ADR</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  <tr>
                    <td className="px-4 py-2.5 font-semibold text-slate-900 bg-slate-50">
                      Actual: Non-Serious
                    </td>
                    <td className="px-4 py-2.5 font-mono text-slate-800">
                      {optMetrics.confusionMatrix.tn}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-slate-800">
                      {optMetrics.confusionMatrix.fp}
                    </td>
                  </tr>
                  <tr>
                    <td className="px-4 py-2.5 font-semibold text-slate-900 bg-slate-50">
                      Actual: Serious ADR
                    </td>
                    <td className="px-4 py-2.5 font-mono text-slate-800">
                      {optMetrics.confusionMatrix.fn}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-slate-800">
                      {optMetrics.confusionMatrix.tp}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>

          <div className="space-y-2">
            <div className="text-sm font-semibold text-slate-900">
              Model Benchmark Comparison (Held-Out Split, N = {audit.valSize})
            </div>
            <div className="overflow-x-auto bg-white border border-slate-200 rounded-[10px]">
              <table className="w-full text-sm text-left border-collapse">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-900">
                  <tr>
                    <th className="px-3 py-2.5 font-semibold">Model Variant</th>
                    <th className="px-3 py-2.5 font-semibold">AUC-ROC</th>
                    <th className="px-3 py-2.5 font-semibold">PR-AUC</th>
                    <th className="px-3 py-2.5 font-semibold">Brier</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  <tr>
                    <td className="px-3 py-2.5 text-slate-600">Legacy v1.0 (Unfiltered)</td>
                    <td className="px-3 py-2.5 font-mono text-slate-600">
                      {validation.previousLegacyAuc.toFixed(3)}
                    </td>
                    <td className="px-3 py-2.5 font-mono text-slate-400">—</td>
                    <td className="px-3 py-2.5 font-mono text-slate-400">—</td>
                  </tr>
                  <tr>
                    <td className="px-3 py-2.5 text-slate-800">Unweighted Baseline v2.0</td>
                    <td className="px-3 py-2.5 font-mono text-slate-800">
                      {baseline.auc.toFixed(3)}
                    </td>
                    <td className="px-3 py-2.5 font-mono text-slate-800">
                      {baseline.prAuc.toFixed(3)}
                    </td>
                    <td className="px-3 py-2.5 font-mono text-slate-800">
                      {baseline.brierScore.toFixed(3)}
                    </td>
                  </tr>
                  <tr className="bg-slate-50/70">
                    <td className="px-3 py-2.5 font-semibold text-slate-900">
                      Monotone Balanced v2.0 (Active)
                    </td>
                    <td className="px-3 py-2.5 font-mono font-bold text-slate-900">
                      {primary.auc.toFixed(3)}
                    </td>
                    <td className="px-3 py-2.5 font-mono font-bold text-slate-900">
                      {primary.prAuc.toFixed(3)}
                    </td>
                    <td className="px-3 py-2.5 font-mono font-bold text-slate-900">
                      {optMetrics.brierScore.toFixed(3)}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </section>

      <hr className="border-slate-200" />

      {/* 3. Local Model Explainability (Exact TreeSHAP) */}
      <section className="space-y-4">
        <h3 className="text-lg font-semibold text-slate-900">
          3. Local Model Explainability (Exact TreeSHAP)
        </h3>
        {!prediction ? (
          <div className="rounded-lg bg-slate-50 border border-slate-200 border-l-4 border-l-slate-900 p-4 text-sm text-slate-700">
            Run a prediction in the <strong>Risk Overview</strong> tab to inspect patient-specific
            exact TreeSHAP attributions across all {TREE_COUNT} monotone LightGBM trees.
          </div>
        ) : (
          <>
            <div className="text-sm text-slate-700 space-y-1">
              <p>
                SHAP (SHapley Additive exPlanations) quantifies how each feature contributes to the
                predicted ADR risk for this patient across all {TREE_COUNT} trained LightGBM trees.
              </p>
              <ul className="list-disc pl-5 text-xs text-slate-600 space-y-0.5">
                <li>Positive values (red) increase predicted risk</li>
                <li>Negative values (blue) decrease predicted risk</li>
                <li>
                  Base value E[f(x)] ={' '}
                  <span className="font-mono font-semibold text-slate-900">
                    {prediction.expectedValue.toFixed(4)}
                  </span>{' '}
                  → Model output f(x) ={' '}
                  <span className="font-mono font-semibold text-slate-900">
                    {prediction.rawLogOdds.toFixed(4)}
                  </span>{' '}
                  (calibrated probability {(prediction.baseProb * 100).toFixed(1)}%)
                </li>
              </ul>
            </div>

            {/* Top Contributing Features Bar Chart */}
            <div className="space-y-2">
              <div className="text-sm font-semibold text-slate-900">
                Top Contributing Features (Patient |SHAP|)
              </div>
              <div className="bg-white border border-slate-200 rounded-[10px] p-4 h-[340px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={shapBarData}
                    layout="vertical"
                    margin={{ top: 8, right: 24, left: 155, bottom: 8 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis type="number" tick={{ fontSize: 11 }} />
                    <YAxis
                      dataKey="feature"
                      type="category"
                      width={150}
                      tick={{ fontSize: 11, fill: '#1e293b' }}
                    />
                    <Tooltip formatter={(v: number) => [v.toFixed(5), '|SHAP value|']} />
                    <Bar dataKey="absShap" fill="#0f172a" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Per-Patient Feature Attribution (Waterfall Plot) */}
            <div className="space-y-2">
              <div className="text-sm font-semibold text-slate-900">
                Per-Patient Feature Attribution (Signed SHAP Decomposition)
              </div>
              <div className="bg-white border border-slate-200 rounded-[10px] p-4 h-[340px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={waterfallData}
                    layout="vertical"
                    margin={{ top: 8, right: 28, left: 175, bottom: 8 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis type="number" tick={{ fontSize: 11 }} />
                    <YAxis
                      dataKey="feature"
                      type="category"
                      width={170}
                      tick={{ fontSize: 11, fill: '#1e293b' }}
                    />
                    <ReferenceLine x={0} stroke="#475569" />
                    <Tooltip
                      formatter={(v: number) => [
                        `${v >= 0 ? '+' : ''}${v.toFixed(5)}`,
                        'SHAP Contribution (log-odds)',
                      ]}
                    />
                    <Bar dataKey="shapValue" radius={[4, 4, 4, 4]}>
                      {waterfallData.map((entry, idx) => (
                        <Cell
                          key={idx}
                          fill={entry.shapValue >= 0 ? '#dc2626' : '#2563eb'}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Automated Feature Interpretation */}
            <div className="space-y-2 pt-2">
              <h3 className="text-lg font-semibold text-slate-900">
                4. Automated Feature Interpretation
              </h3>
              <div className="bg-white border border-slate-200 rounded-[10px] p-4 space-y-1.5 text-sm text-slate-700">
                {prediction.explanations.map((line, i) => (
                  <div key={i}>{line}</div>
                ))}
              </div>
            </div>
          </>
        )}
      </section>

      <p className="text-xs text-slate-500">
        SHAP explanations describe model behavior and feature contribution. They do not establish
        biological causality.
      </p>
    </div>
  );
};

// =================================================
// TAB 6 — MODEL ARCHITECTURE & TRANSPARENCY
// =================================================
export const ModelExplanationTab: React.FC = () => {
  const { audit, crossValidation, hyperparameters, validation } = TRAINING_REPORT;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-slate-900">Model Architecture &amp; Transparency</h2>
        <p className="mt-2 text-sm text-slate-700 leading-relaxed">
          This section provides structural and methodological transparency regarding the ADR
          prediction framework. The goal is to enable reproducibility, critical evaluation, and
          scientific validation of model outputs.
        </p>
      </div>

      <hr className="border-slate-200" />

      {/* 1. Model Specifications */}
      <section className="space-y-3">
        <h3 className="text-lg font-semibold text-slate-900">1. Model Specifications</h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm text-slate-700">
          <div className="bg-white border border-slate-200 rounded-[10px] p-4 space-y-2">
            <div>
              <strong className="text-slate-900">Algorithm:</strong> Monotone-Constrained LightGBM
              ({MODEL_VERSION}, {TREE_COUNT} trees)
            </div>
            <div>
              <strong className="text-slate-900">Task:</strong> Binary Classification (Serious vs.
              Non-Serious Sertraline ADR)
            </div>
            <div>
              <strong className="text-slate-900">Cleaned Training Cohort:</strong>
              <ul className="list-disc pl-5 mt-1 space-y-0.5">
                <li>
                  {audit.rawFetched.toLocaleString()} raw FDA FAERS reports (2015–2026) →{' '}
                  {audit.cleanSampleCount.toLocaleString()} clean adult Primary-Suspect cases
                </li>
                <li>
                  {audit.trainSize} train / {audit.valSize} held-out validation (stratified 80/20)
                </li>
                <li>
                  Hyperparameters: depth={hyperparameters.maxDepth}, leaves={hyperparameters.maxLeaves},
                  lr={hyperparameters.learningRate}, L2={hyperparameters.regLambda}, L1=
                  {hyperparameters.regAlpha}
                </li>
              </ul>
            </div>
            <div>
              <strong className="text-slate-900">Active Non-Constant Features:</strong>{' '}
              {EXPECTED_FEATURES.length} ({audit.constantFeaturesPruned} constant columns pruned)
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-[10px] p-4 space-y-2">
            <div className="font-semibold text-slate-900">Leakage-Free Validation Performance:</div>
            <ul className="list-disc pl-5 space-y-1">
              <li>
                Held-out AUC-ROC (Monotone Balanced):{' '}
                <strong className="font-mono text-slate-900">
                  {validation.primary.auc.toFixed(3)}
                </strong>{' '}
                (up from {validation.previousLegacyAuc.toFixed(3)} legacy)
              </li>
              <li>
                Held-out AUC-ROC (Unweighted Baseline):{' '}
                <span className="font-mono">{validation.baseline.auc.toFixed(3)}</span>
              </li>
              <li>
                {crossValidation.folds}-Fold Stratified CV AUC:{' '}
                <span className="font-mono">
                  {crossValidation.aucMean.toFixed(3)} ± {crossValidation.aucStd.toFixed(3)}
                </span>
              </li>
              <li>
                PR-AUC: <span className="font-mono">{validation.primary.prAuc.toFixed(3)}</span> |
                Brier:{' '}
                <span className="font-mono">
                  {validation.primary.metricsAtOptimal.brierScore.toFixed(3)}
                </span>
              </li>
              <li>
                Excluded leaky columns:{' '}
                <span className="font-mono text-xs">{audit.leakyFeaturesExcluded.join(', ')}</span>
              </li>
            </ul>
            <p className="text-xs text-slate-500 pt-2">
              Performance metrics reflect strict leakage-free validation on cleaned Primary-Suspect
              FAERS reports with zero heuristic probability overrides.
            </p>
          </div>
        </div>
      </section>

      <hr className="border-slate-200" />

      {/* 2. Applicability Domain */}
      <section className="space-y-3">
        <h3 className="text-lg font-semibold text-slate-900">
          2. Applicability Domain &amp; Limitations
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm text-slate-700">
          <div className="bg-white border border-slate-200 rounded-[10px] p-4">
            <strong className="text-slate-900">Target Population:</strong>
            <ul className="list-disc pl-5 mt-2 space-y-1">
              <li>Adults (18–95 years) prescribed sertraline as primary suspect therapy</li>
              <li>Depression, anxiety, OCD, PTSD, and related SSRI indications</li>
              <li>Monotherapy through multi-drug polypharmacy (1–15 concomitant drugs)</li>
              <li>Routine hepatic and multi-omics susceptibility stratification</li>
            </ul>
          </div>
          <div className="bg-white border border-slate-200 rounded-[10px] p-4">
            <strong className="text-slate-900">Model Limitations:</strong>
            <ul className="list-disc pl-5 mt-2 space-y-1">
              <li>Pediatric cases (&lt;18 years) excluded during dataset cleaning</li>
              <li>Spontaneous FAERS reports lack true denominator incidence rates</li>
              <li>Omics/PGx training signals derived via concomitant-drug phenoconversion proxies</li>
              <li>Does not incorporate medication adherence or longitudinal lab trajectories</li>
            </ul>
          </div>
        </div>
      </section>

      <hr className="border-slate-200" />

      {/* 3. Global Feature Importance */}
      <section className="space-y-3">
        <h3 className="text-lg font-semibold text-slate-900">
          3. Global Feature Importance (Mean |TreeSHAP|)
        </h3>
        <div className="bg-white border border-slate-200 rounded-[10px] p-4 h-[360px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={GLOBAL_FEATURE_IMPORTANCE}
              layout="vertical"
              margin={{ top: 8, right: 24, left: 175, bottom: 8 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis type="number" tick={{ fontSize: 11 }} />
              <YAxis
                dataKey="feature"
                type="category"
                width={170}
                tick={{ fontSize: 12, fill: '#1e293b' }}
              />
              <Tooltip formatter={(v: number) => [v.toFixed(4), 'Global Mean |SHAP|']} />
              <Bar
                dataKey="importance"
                name="Global Mean |SHAP|"
                fill="#0f172a"
                radius={[0, 4, 4, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
        <p className="text-sm text-slate-700">
          Feature rankings reflect exact Global Mean |TreeSHAP| across the held-out cleaned FAERS
          validation cohort. Biological sex, weight-normalized dose (mg/kg), concomitant drug
          burden, age-dose interaction, and CNS/metabolic composite risk indices drive prediction
          discrimination.
        </p>
      </section>

      <hr className="border-slate-200" />

      {/* 4. Model Inference Workflow */}
      <section className="space-y-3">
        <h3 className="text-lg font-semibold text-slate-900">4. Model Inference Workflow</h3>
        <ol className="list-decimal pl-5 space-y-1.5 text-sm text-slate-700 bg-white border border-slate-200 rounded-[10px] p-4 pl-9">
          <li>
            <strong className="text-slate-900">Input Acquisition:</strong> Patient clinical and
            omics features
          </li>
          <li>
            <strong className="text-slate-900">Feature Engineering:</strong> Scaling, interaction
            encoding
          </li>
          <li>
            <strong className="text-slate-900">Gradient Boosting Ensemble:</strong> Sequential
            LightGBM decision trees
          </li>
          <li>
            <strong className="text-slate-900">Probability Calibration:</strong> Sigmoid
            transformation
          </li>
          <li>
            <strong className="text-slate-900">Risk Output:</strong> Continuous ADR probability
            (0–1)
          </li>
          <li>
            <strong className="text-slate-900">Clinical Translation:</strong> Risk category
            assignment &amp; interpretation
          </li>
        </ol>
      </section>

      <p className="text-xs text-slate-500">
        This system is designed for research and decision-support purposes. Model outputs should be
        interpreted in conjunction with clinical expertise.
      </p>
    </div>
  );
};

// =================================================
// TAB 7 — BACKGROUND & SCIENTIFIC CONTEXT
// =================================================
export const BackgroundTab: React.FC = () => {
  return (
    <div className="space-y-6 text-sm text-slate-700 leading-relaxed">
      <div>
        <h2 className="text-2xl font-bold text-slate-900">
          Scientific Background: Sertraline &amp; ADR Risk Modeling
        </h2>
        <p className="mt-2">
          This section provides pharmacological, mechanistic, and systems-level context for
          sertraline-associated adverse drug reactions (ADRs).
        </p>
      </div>

      <hr className="border-slate-200" />

      <section className="space-y-2">
        <h3 className="text-lg font-semibold text-slate-900">1. Drug Overview</h3>
        <p>
          <strong className="text-slate-900">Sertraline</strong> is a selective serotonin reuptake
          inhibitor (SSRI) widely used in the treatment of:
        </p>
        <ul className="list-disc pl-5 space-y-1">
          <li>Major Depressive Disorder (MDD)</li>
          <li>Generalized Anxiety Disorder (GAD)</li>
          <li>Obsessive–Compulsive Disorder (OCD)</li>
          <li>Panic Disorder (PD)</li>
          <li>Social Anxiety Disorder (SAD)</li>
          <li>Post-Traumatic Stress Disorder (PTSD)</li>
          <li>Premenstrual Dysphoric Disorder (PMDD)</li>
        </ul>
        <p>
          It is marketed globally under multiple brand names and is among the most prescribed SSRIs.
        </p>
      </section>

      <hr className="border-slate-200" />

      <section className="space-y-2">
        <h3 className="text-lg font-semibold text-slate-900">2. Mechanism of Action</h3>
        <p>
          Sertraline selectively inhibits the serotonin transporter (SERT, encoded by{' '}
          <em>SLC6A4</em>), reducing presynaptic serotonin reuptake and increasing synaptic
          serotonin availability.
        </p>
        <p>
          Enhanced serotonergic neurotransmission contributes to therapeutic effects, but excessive
          serotonergic activity may also underlie adverse events including:
        </p>
        <ul className="list-disc pl-5 space-y-1">
          <li>Gastrointestinal intolerance</li>
          <li>Central nervous system activation (insomnia, agitation)</li>
          <li>Sexual dysfunction</li>
          <li>Serotonin toxicity in polypharmacy settings</li>
        </ul>
      </section>

      <hr className="border-slate-200" />

      <section className="space-y-2">
        <h3 className="text-lg font-semibold text-slate-900">
          3. Pharmacokinetics &amp; Pharmacogenomic Modifiers
        </h3>
        <div className="space-y-1.5">
          <p>
            <strong className="text-slate-900">Absorption:</strong> Peak plasma concentrations
            typically occur 4–8 hours post-dose.
          </p>
          <p>
            <strong className="text-slate-900">Metabolism:</strong> Primarily hepatic via CYP2C19;
            minor contributions from CYP2D6 and CYP3A4.
          </p>
          <p>
            <strong className="text-slate-900">Protein Binding:</strong> Approximately 98%.
          </p>
          <p>
            <strong className="text-slate-900">Elimination Half-Life:</strong> 24–26 hours.
          </p>
          <p>
            Genetic polymorphisms in <em>CYP2C19</em> significantly influence systemic exposure.
            Poor metabolizers demonstrate elevated plasma concentrations and increased ADR risk.
          </p>
        </div>
      </section>

      <hr className="border-slate-200" />

      <section className="space-y-2">
        <h3 className="text-lg font-semibold text-slate-900">
          4. Established Adverse Drug Reactions
        </h3>
        <div>
          <strong className="text-slate-900">Common ADRs (10–30% incidence):</strong>
          <ul className="list-disc pl-5 mt-1 space-y-1">
            <li>Gastrointestinal: Nausea, diarrhea, dyspepsia</li>
            <li>Neurological: Dizziness, insomnia, headache</li>
            <li>Sexual dysfunction: Reduced libido, delayed ejaculation</li>
            <li>General: Sweating, fatigue</li>
          </ul>
        </div>
        <div className="pt-2">
          <strong className="text-slate-900">Serious or Rare ADRs (&lt;1% incidence):</strong>
          <ul className="list-disc pl-5 mt-1 space-y-1">
            <li>Serotonin syndrome (particularly in polypharmacy)</li>
            <li>QT interval prolongation</li>
            <li>Hyponatremia (SIADH, elderly risk)</li>
            <li>Increased bleeding risk</li>
            <li>Withdrawal phenomena upon abrupt discontinuation</li>
          </ul>
        </div>
      </section>

      <hr className="border-slate-200" />

      <section className="space-y-2">
        <h3 className="text-lg font-semibold text-slate-900">
          5. Multi-Omics Insights into ADR Susceptibility
        </h3>
        <p>Emerging systems pharmacology research indicates that ADR susceptibility is influenced by:</p>
        <ul className="list-disc pl-5 space-y-1.5">
          <li>
            <strong className="text-slate-900">Transcriptomics:</strong> Baseline neuroinflammatory
            gene expression correlates with GI and CNS ADR risk.
          </li>
          <li>
            <strong className="text-slate-900">Proteomics:</strong> Variability in SERT abundance
            and blood–brain barrier transport proteins modifies CNS exposure.
          </li>
          <li>
            <strong className="text-slate-900">Metabolomics:</strong> Altered tryptophan–kynurenine
            metabolism is associated with inflammatory burden and symptom severity.
          </li>
          <li>
            <strong className="text-slate-900">Systems Integration:</strong> Multi-omics clustering
            reveals patient subgroups with distinct pharmacokinetic and pharmacodynamic profiles.
          </li>
        </ul>
      </section>

      <hr className="border-slate-200" />

      <section className="space-y-2">
        <h3 className="text-lg font-semibold text-slate-900">
          6. Rationale for Predictive Modeling
        </h3>
        <ul className="list-disc pl-5 space-y-1">
          <li>Early identification of high-risk individuals</li>
          <li>Dose optimization strategies</li>
          <li>Precision pharmacology frameworks</li>
          <li>Augmented pharmacovigilance signal detection</li>
          <li>Reduction of preventable hospitalizations</li>
        </ul>
        <p>
          Integration of clinical, genomic, and omics data enables individualized risk
          stratification beyond population-level incidence estimates.
        </p>
      </section>

      <hr className="border-slate-200" />

      <section className="space-y-2">
        <h3 className="text-lg font-semibold text-slate-900">
          7. References &amp; Scientific Sources
        </h3>
        <ul className="list-disc pl-5 space-y-1">
          <li>U.S. Food and Drug Administration (FDA). FAERS Public Dashboard.</li>
          <li>CPIC Guidelines for CYP2C19 and SSRI Dosing.</li>
          <li>LightGBM: Ke et al., Advances in Neural Information Processing Systems (2017).</li>
          <li>
            Lundberg &amp; Lee. A Unified Approach to Interpreting Model Predictions (SHAP). NIPS
            (2017).
          </li>
          <li>Systems Pharmacology Literature on SSRI Multi-Omics Integration.</li>
        </ul>
      </section>

      <p className="text-xs text-slate-500">
        This background summary is provided for research and educational purposes. Clinical
        application requires guideline-based evaluation.
      </p>
    </div>
  );
};
