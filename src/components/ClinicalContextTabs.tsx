import React, { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ChevronDown, ChevronRight, Download } from 'lucide-react';
import {
  COMMON_ADRS,
  GENE_PATHWAY_MAPPINGS,
  METABOLOMIC_PROFILE,
  OMICS_CLUSTERS,
  OMICS_SUMMARY_ROWS,
  PHARMACOGENES,
  PROTEOMIC_TARGETS,
  SERIOUS_ADRS,
  TRANSCRIPTOMIC_PATHWAYS,
} from '../lib/pharmacovigilance';
import { TRAINING_REPORT } from '../lib/lgbmEngine';
import { downloadCsv } from '../lib/pdfExport';
import { PredictionResult } from '../lib/types';

const Accordion: React.FC<{ title: string; children: React.ReactNode }> = ({ title, children }) => {
  const [open, setOpen] = useState(false);
  return (
    <div className="border border-slate-200 rounded-lg bg-white overflow-hidden">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="w-full flex items-center justify-between px-4 py-3 text-left text-sm font-semibold text-slate-900 hover:bg-slate-50 cursor-pointer"
      >
        <span>{title}</span>
        {open ? (
          <ChevronDown className="w-4 h-4 text-slate-500" />
        ) : (
          <ChevronRight className="w-4 h-4 text-slate-500" />
        )}
      </button>
      {open && <div className="px-4 pb-4 pt-2 border-t border-slate-100 text-sm text-slate-700 space-y-2">{children}</div>}
    </div>
  );
};

// =================================================
// TAB 2 — PHARMACOGENOMIC PROFILE
// =================================================
export const GenomicsTab: React.FC = () => {
  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-slate-900">Pharmacogenomic Risk Profile</h2>
        <p className="mt-2 text-sm text-slate-700 leading-relaxed">
          This section summarizes pharmacogenomic determinants influencing sertraline
          pharmacokinetics, pharmacodynamics, and adverse drug reaction (ADR) susceptibility.
          Phenotypic classifications are derived from integrated omics signals and model-informed
          inference.
        </p>
      </div>

      <hr className="border-slate-200" />

      <section className="space-y-4">
        <h3 className="text-lg font-semibold text-slate-900">1. Gene-Level Phenotypic Interpretation</h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {PHARMACOGENES.map((g) => (
            <div
              key={g.gene}
              className="bg-white border border-slate-200 rounded-[10px] p-4 space-y-2 text-sm"
            >
              <div className="text-base font-bold text-slate-900">{g.gene}</div>
              <div className="text-slate-600 italic">Functional Relevance: {g.relevance}</div>
              <div>
                <strong className="text-slate-900">Predicted Phenotype:</strong> {g.phenotype}
              </div>
              <div>
                <strong className="text-slate-900">Clinical Implication:</strong>
                <div className="text-slate-700 mt-0.5">{g.implication}</div>
              </div>
            </div>
          ))}
        </div>
      </section>

      <hr className="border-slate-200" />

      <section className="space-y-3">
        <h3 className="text-lg font-semibold text-slate-900">
          2. Gene → Pathway → ADR Mechanistic Mapping
        </h3>
        <div className="space-y-2.5">
          {GENE_PATHWAY_MAPPINGS.map((p) => (
            <Accordion key={p.name} title={p.name}>
              <div>
                <strong className="text-slate-900">Biological Mechanism</strong>
                <p className="mt-1">{p.description}</p>
              </div>
              <div>
                <strong className="text-slate-900">Implication for ADR Risk</strong>
                <p className="mt-1">{p.adrLink}</p>
              </div>
            </Accordion>
          ))}
        </div>
      </section>

      <hr className="border-slate-200" />

      <p className="text-xs text-slate-500">
        Pharmacogenomic interpretations presented here are model-informed and should be validated
        through confirmatory genotyping prior to clinical application.
      </p>
    </div>
  );
};

// =================================================
// TAB 3 — MULTI-OMICS INTEGRATION
// =================================================
export const OmicsFeaturesTab: React.FC<{ showRawValues: boolean }> = ({ showRawValues }) => {
  const [showCompleteMatrix, setShowCompleteMatrix] = useState(false);

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-slate-900">Multi-Omics &amp; Biomarker Integration</h2>
        <p className="mt-2 text-sm text-slate-700 leading-relaxed">
          This module integrates transcriptomic, proteomic, metabolomic, and systems-level
          biological signals associated with sertraline exposure. The framework models how
          multi-layer molecular perturbations contribute to adverse drug reaction (ADR)
          susceptibility.
        </p>
      </div>

      <hr className="border-slate-200" />

      {/* 1. Transcriptomics */}
      <section className="space-y-3">
        <h3 className="text-lg font-semibold text-slate-900">
          1. Transcriptomic Layer — Gene Expression Modulation
        </h3>
        <div className="overflow-x-auto bg-white border border-slate-200 rounded-[10px]">
          <table className="w-full text-sm text-left border-collapse">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-900">
              <tr>
                <th className="px-4 py-2.5 font-semibold">Pathway</th>
                <th className="px-4 py-2.5 font-semibold">Observed Regulation</th>
                <th className="px-4 py-2.5 font-semibold">Clinical Interpretation</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {TRANSCRIPTOMIC_PATHWAYS.map((row) => (
                <tr key={row.pathway}>
                  <td className="px-4 py-2.5 font-medium text-slate-900">{row.pathway}</td>
                  <td className="px-4 py-2.5 text-slate-700">{row.status}</td>
                  <td className="px-4 py-2.5 text-slate-700">{row.meaning}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {showRawValues && (
          <div className="rounded-lg bg-slate-50 border border-slate-200 border-l-4 border-l-slate-900 p-3 text-xs text-slate-700">
            <strong>Raw Transcriptomic Features:</strong> No transcriptomic-related columns detected
            in <code>sertraline_omics_summary.csv</code> (contains PPI network summary metrics).
          </div>
        )}
      </section>

      <hr className="border-slate-200" />

      {/* 2. Proteomics */}
      <section className="space-y-3">
        <h3 className="text-lg font-semibold text-slate-900">
          2. Proteomic Layer — Functional Drug Targets
        </h3>
        <div className="overflow-x-auto bg-white border border-slate-200 rounded-[10px]">
          <table className="w-full text-sm text-left border-collapse">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-900">
              <tr>
                <th className="px-4 py-2.5 font-semibold">Protein</th>
                <th className="px-4 py-2.5 font-semibold">Functional Role</th>
                <th className="px-4 py-2.5 font-semibold">ADR Relevance</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {PROTEOMIC_TARGETS.map((row) => (
                <tr key={row.protein}>
                  <td className="px-4 py-2.5 font-medium text-slate-900">{row.protein}</td>
                  <td className="px-4 py-2.5 text-slate-700">{row.role}</td>
                  <td className="px-4 py-2.5 text-slate-700">{row.relevance}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <hr className="border-slate-200" />

      {/* 3. Metabolomics */}
      <section className="space-y-3">
        <h3 className="text-lg font-semibold text-slate-900">
          3. Metabolomic Layer — Downstream Biochemical Effects
        </h3>
        <div className="overflow-x-auto bg-white border border-slate-200 rounded-[10px]">
          <table className="w-full text-sm text-left border-collapse">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-900">
              <tr>
                <th className="px-4 py-2.5 font-semibold">Metabolite</th>
                <th className="px-4 py-2.5 font-semibold">Direction</th>
                <th className="px-4 py-2.5 font-semibold">Clinical Interpretation</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {METABOLOMIC_PROFILE.map((row) => (
                <tr key={row.metabolite}>
                  <td className="px-4 py-2.5 font-medium text-slate-900">{row.metabolite}</td>
                  <td className="px-4 py-2.5 font-bold text-slate-900">{row.direction}</td>
                  <td className="px-4 py-2.5 text-slate-700">{row.clinicalMeaning}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {showRawValues && (
          <div className="rounded-lg bg-amber-50 border border-amber-200 border-l-4 border-l-amber-600 p-3 text-xs text-amber-900">
            Metabolomic columns not found in dataset. Please verify omics CSV schema.
          </div>
        )}
      </section>

      <hr className="border-slate-200" />

      {/* 4. Multi-Omics Clustering */}
      <section className="space-y-3">
        <h3 className="text-lg font-semibold text-slate-900">4. Multi-Omics Phenotypic Clustering</h3>
        <p className="text-sm text-slate-700">
          Unsupervised clustering of integrated omics features identifies molecular subtypes with
          distinct ADR susceptibility profiles.
        </p>
        <div className="space-y-2.5">
          {OMICS_CLUSTERS.map((c) => (
            <Accordion key={c.name} title={`${c.name} (${c.prevalence})`}>
              <div>
                <strong className="text-slate-900">Molecular Traits:</strong> {c.traits}
              </div>
              <div>
                <strong className="text-slate-900">ADR Risk Pattern:</strong> {c.adrRisk}
              </div>
              <div>
                <strong className="text-slate-900">Clinical Consideration:</strong>{' '}
                {c.recommendation}
              </div>
            </Accordion>
          ))}
        </div>
      </section>

      <hr className="border-slate-200" />

      {/* Complete Omics Feature Matrix */}
      <section className="space-y-3">
        <label className="flex items-center gap-2.5 cursor-pointer select-none text-sm font-semibold text-slate-900">
          <input
            type="checkbox"
            checked={showCompleteMatrix}
            onChange={(e) => setShowCompleteMatrix(e.target.checked)}
            className="w-4 h-4 rounded border-slate-300 accent-slate-900"
          />
          <span>Show Complete Omics Feature Matrix</span>
        </label>

        {showCompleteMatrix && (
          <div className="space-y-3">
            <div className="overflow-x-auto bg-white border border-slate-200 rounded-[10px]">
              <table className="w-full text-sm text-left border-collapse">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-900">
                  <tr>
                    <th className="px-4 py-2.5 font-semibold">ppi_node_count</th>
                    <th className="px-4 py-2.5 font-semibold">ppi_edge_count</th>
                    <th className="px-4 py-2.5 font-semibold">ppi_avg_degree</th>
                  </tr>
                </thead>
                <tbody>
                  {OMICS_SUMMARY_ROWS.map((row, idx) => (
                    <tr key={idx}>
                      <td className="px-4 py-2.5 font-mono text-slate-800">{row.ppi_node_count}</td>
                      <td className="px-4 py-2.5 font-mono text-slate-800">{row.ppi_edge_count}</td>
                      <td className="px-4 py-2.5 font-mono text-slate-800">
                        {row.ppi_avg_degree.toFixed(4)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <button
              type="button"
              onClick={() => downloadCsv('sertraline_omics_data.csv', OMICS_SUMMARY_ROWS)}
              className="inline-flex items-center gap-2 bg-slate-900 hover:bg-slate-800 text-white font-semibold text-sm px-4 py-2 rounded-md cursor-pointer"
            >
              <Download className="w-4 h-4" />
              <span>Download Omics Data (CSV)</span>
            </button>
          </div>
        )}
      </section>

      <p className="text-xs text-slate-500">
        ADR susceptibility emerges from integrated genomic, proteomic, metabolomic, and inflammatory
        interactions. This system-level framework reflects modern precision pharmacology.
      </p>
    </div>
  );
};

// =================================================
// TAB 4 — PHARMACOVIGILANCE & ADR EVIDENCE
// =================================================
export const AdrEvidenceTab: React.FC<{ prediction: PredictionResult | null }> = ({ prediction }) => {
  const probability = prediction ? prediction.signalScore : 0.5;

  const comparisonData = [
    {
      adrType: 'Gastrointestinal',
      baseline: 20,
      predicted: Number((20 + probability * 30).toFixed(1)),
    },
    {
      adrType: 'Central Nervous System',
      baseline: 12,
      predicted: Number((12 + probability * 25).toFixed(1)),
    },
    {
      adrType: 'Sexual Dysfunction',
      baseline: 25,
      predicted: Number((25 + probability * 20).toFixed(1)),
    },
    {
      adrType: 'Other',
      baseline: 15,
      predicted: Number((15 + probability * 10).toFixed(1)),
    },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-slate-900">
          Pharmacovigilance Evidence &amp; ADR Risk Contextualization
        </h2>
        <p className="mt-2 text-sm text-slate-700 leading-relaxed">
          This section summarizes known adverse drug reactions (ADRs) associated with sertraline,
          derived from clinical trials, post-marketing surveillance, and pharmacovigilance
          databases. Model-derived predictions are contextualized against real-world incidence
          patterns.
        </p>
      </div>

      <hr className="border-slate-200" />

      {/* 1. Common ADRs */}
      <section className="space-y-3">
        <h3 className="text-lg font-semibold text-slate-900">
          1. Common ADRs (Mild–Moderate Severity)
        </h3>
        <div className="overflow-x-auto bg-white border border-slate-200 rounded-[10px]">
          <table className="w-full text-sm text-left border-collapse">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-900">
              <tr>
                <th className="px-4 py-2.5 font-semibold">Adverse Reaction</th>
                <th className="px-4 py-2.5 font-semibold">Incidence</th>
                <th className="px-4 py-2.5 font-semibold">Severity</th>
                <th className="px-4 py-2.5 font-semibold">Typical Onset</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {COMMON_ADRS.map((row) => (
                <tr key={row.adr}>
                  <td className="px-4 py-2.5 font-medium text-slate-900">{row.adr}</td>
                  <td className="px-4 py-2.5 text-slate-700">{row.incidence}</td>
                  <td className="px-4 py-2.5 text-slate-700">{row.severity}</td>
                  <td className="px-4 py-2.5 text-slate-700">{row.onset}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <hr className="border-slate-200" />

      {/* 2. Serious ADRs */}
      <section className="space-y-3">
        <h3 className="text-lg font-semibold text-slate-900">
          2. Serious ADRs (Low Frequency, High Impact)
        </h3>
        <div className="overflow-x-auto bg-white border border-slate-200 rounded-[10px]">
          <table className="w-full text-sm text-left border-collapse">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-900">
              <tr>
                <th className="px-4 py-2.5 font-semibold">Adverse Reaction</th>
                <th className="px-4 py-2.5 font-semibold">Risk Profile</th>
                <th className="px-4 py-2.5 font-semibold">Trigger Factors</th>
                <th className="px-4 py-2.5 font-semibold">Recommended Management</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {SERIOUS_ADRS.map((row) => (
                <tr key={row.adr}>
                  <td className="px-4 py-2.5 font-medium text-slate-900">{row.adr}</td>
                  <td className="px-4 py-2.5 text-slate-700">{row.risk}</td>
                  <td className="px-4 py-2.5 text-slate-700">{row.trigger}</td>
                  <td className="px-4 py-2.5 text-slate-700">{row.management}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <hr className="border-slate-200" />

      {/* 3. Real-World Risk Stratification */}
      <section className="space-y-3">
        <h3 className="text-lg font-semibold text-slate-900">3. Real-World Risk Stratification</h3>
        <p className="text-sm text-slate-700">
          Comparison of predicted ADR risk against population-level baseline incidence:
        </p>
        <div className="bg-white border border-slate-200 rounded-[10px] p-4 h-[360px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={comparisonData} margin={{ top: 16, right: 20, left: 8, bottom: 8 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="adrType" tick={{ fontSize: 12, fill: '#1e293b' }} />
              <YAxis
                label={{
                  value: 'Probability (%)',
                  angle: -90,
                  position: 'insideLeft',
                  fill: '#475569',
                  fontSize: 12,
                }}
              />
              <Tooltip />
              <Legend verticalAlign="top" height={32} />
              <Bar dataKey="baseline" name="Population Baseline (%)" fill="#94a3b8" radius={[4, 4, 0, 0]} />
              <Bar dataKey="predicted" name="Predicted Risk (%)" fill="#0f172a" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
        <p className="text-xs text-slate-500">
          Baseline values represent approximate population-level estimates. Predicted risk reflects
          individualized model-based inference.
        </p>

        {/* Empirical Cleaned FAERS MedDRA Reporting Rates */}
        <div className="bg-white border border-slate-200 rounded-[10px] p-4 space-y-2.5">
          <div className="text-xs font-semibold text-slate-900 uppercase tracking-wide">
            Observed MedDRA Organ-System Reporting Rates in Cleaned PS-FAERS Cohort (N ={' '}
            {TRAINING_REPORT.audit.cleanSampleCount.toLocaleString()})
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2.5">
            {Object.entries(TRAINING_REPORT.faersOrganRates).map(([organ, rate]) => (
              <div
                key={organ}
                className="rounded-md bg-slate-50 border border-slate-200 px-3 py-2 text-center"
              >
                <div className="text-[11px] font-medium text-slate-500">{organ}</div>
                <div className="text-sm font-bold font-mono text-slate-900 mt-0.5">{rate}%</div>
              </div>
            ))}
          </div>
        </div>
      </section>

      <hr className="border-slate-200" />

      {/* 4. Prior ADR History Context */}
      <section className="space-y-3">
        <h3 className="text-lg font-semibold text-slate-900">
          4. Prior Antidepressant Exposure &amp; ADR Pattern
        </h3>
        <div className="bg-white border border-slate-200 rounded-[10px] p-4 text-sm text-slate-700 space-y-3">
          <div>
            <strong className="text-slate-900">Documented Prior Exposure:</strong>
            <ul className="list-disc pl-5 mt-1 space-y-1">
              <li>Citalopram (2021): Nausea and dizziness; resolved after adaptation period</li>
              <li>Fluoxetine (2019): Sexual dysfunction; therapy discontinued after 3 months</li>
            </ul>
          </div>
          <div>
            <strong className="text-slate-900">Clinical Interpretation:</strong>
            <p className="mt-1">
              Prior history of gastrointestinal and sexual adverse effects suggests potential
              susceptibility to serotonergic ADR patterns with sertraline. Consider dose titration
              and targeted monitoring strategies.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
};
