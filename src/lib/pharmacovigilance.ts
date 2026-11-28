import { TRAINING_REPORT } from './lgbmEngine';
import { PatientInputs, PredictionResult } from './types';

/**
 * Generates concise clinical & multi-omics context bullets explaining
 * active patient risk modifiers alongside the LightGBM TreeSHAP output.
 * NOTE: The predicted probability itself now comes directly from the
 * trained, monotone-constrained FAERS LightGBM v2.0 model (no ad-hoc override).
 */
export function summarizeClinicalRiskFactors(inputs: PatientInputs): string[] {
  const reasons: string[] = [];

  if (inputs.age >= 65) {
    reasons.push('Elderly age (≥65 yr) increases CNS sensitivity and SIADH/hyponatremia risk');
  }
  if (inputs.dose >= 100) {
    reasons.push(`High sertraline dose (${inputs.dose} mg/day) elevates serotonergic, GI, and CNS exposure`);
  }
  if (inputs.polypharmacy || inputs.concomitantDrugCount >= 3) {
    reasons.push(
      `Polypharmacy (${inputs.concomitantDrugCount} concomitant medications) increases CYP and serotonergic interaction risk`
    );
  }
  if (inputs.liverDisease) {
    reasons.push('Known hepatic impairment reduces sertraline clearance and raises systemic plasma exposure');
  }
  if (inputs.cyp2c19Status === 'Poor' || inputs.cyp2c19Status === 'Intermediate') {
    reasons.push(`CYP2C19 ${inputs.cyp2c19Status} metabolizer status slows primary hepatic clearance`);
  }
  if (inputs.pGpActivity === 'Low') {
    reasons.push('Reduced P-glycoprotein (ABCB1) efflux activity elevates CNS drug exposure');
  }
  if (inputs.sertProtein === 'High' || inputs.sertExpression === 'High') {
    reasons.push('Elevated SERT (SLC6A4) availability intensifies serotonergic pharmacodynamic signaling');
  }
  if (inputs.gutMicrobiome === 'Moderate Dysbiosis') {
    reasons.push('Moderate gut microbiome dysbiosis elevates GI adverse reaction susceptibility');
  } else if (inputs.gutMicrobiome === 'Severe Dysbiosis') {
    reasons.push('Severe gut microbiome dysbiosis strongly increases GI and mucosal ADR risk');
  }
  if (inputs.neuroinflammation >= 0.5 || inputs.cytokineActivity >= 0.5) {
    reasons.push('Elevated neuroinflammatory / cytokine activation increases CNS & immune ADR susceptibility');
  }
  if (inputs.bbbIntegrity <= -0.5) {
    reasons.push('Compromised blood–brain barrier integrity increases CNS sertraline penetration');
  }
  if (inputs.epigeneticSilencing >= 0.6) {
    reasons.push('Elevated epigenetic silencing index alters downstream drug-response pathways');
  }

  if (reasons.length === 0) {
    reasons.push('No major high-risk clinical, pharmacogenomic, or multi-omics modifiers active');
  }

  return reasons;
}

/**
 * Signal priority tiers aligned with README methodology & calibrated LightGBM v2:
 * - Low Signal Priority: P(ADR) < 0.40
 * - Moderate Signal Priority: 0.40 <= P(ADR) < 0.65
 * - High Signal Priority: P(ADR) >= 0.65
 */
export function getRiskCategory(score: number): {
  label: string;
  tone: 'risk-high' | 'risk-moderate' | 'risk-low';
} {
  if (score >= 0.65) {
    return { label: 'High Priority Signal', tone: 'risk-high' };
  }
  if (score >= 0.4) {
    return { label: 'Moderate Priority Signal', tone: 'risk-moderate' };
  }
  return { label: 'Low Priority Signal', tone: 'risk-low' };
}

export function getConfidenceInfo(score: number): {
  label: 'High confidence' | 'Moderate confidence' | 'Low confidence';
  value: number;
} {
  const confidence = Math.abs(score - 0.5) * 2;
  if (confidence > 0.5) {
    return { label: 'High confidence', value: confidence };
  }
  if (confidence > 0.25) {
    return { label: 'Moderate confidence', value: confidence };
  }
  return { label: 'Low confidence', value: confidence };
}

export function explainPercentageRisk(percent: number): string {
  if (percent < 40) {
    return 'Low ADR signal priority. Risk profile is below the FAERS decision boundary; standard clinical monitoring is typically sufficient.';
  }
  if (percent < 55) {
    return 'Mild-to-moderate ADR signal priority. Side effects are possible during titration and usually manageable with routine follow-up.';
  }
  if (percent < 65) {
    return 'Moderate ADR signal priority. Clinically relevant risk indicators present; close monitoring and dose optimization advised.';
  }
  if (percent < 80) {
    return 'High ADR signal priority. Strong clinical and multi-omics risk indicators detected; enhanced pharmacovigilance recommended.';
  }
  return 'Very high ADR signal priority. Priority pharmacovigilance concern; evaluate dose reduction or alternative therapeutic strategies.';
}

/**
 * Computes patient-specific organ susceptibility weighted by both the calibrated
 * LightGBM ADR probability and real FAERS MedDRA organ-system reaction baselines.
 */
export function getOrganSpecificRisks(
  probability: number,
  inputs?: PatientInputs
): Array<{ organ: string; risk: number }> {
  const clamp = (v: number) => Number(Math.max(0.05, Math.min(0.98, v)).toFixed(3));
  const cnsBoost = inputs
    ? (inputs.bbbIntegrity < 0 ? 0.06 : 0) +
      (inputs.neuroinflammation > 0.5 ? 0.05 : 0) +
      (inputs.pGpActivity === 'Low' ? 0.05 : 0)
    : 0;
  const giBoost = inputs
    ? (inputs.gutMicrobiome === 'Severe Dysbiosis'
        ? 0.1
        : inputs.gutMicrobiome === 'Moderate Dysbiosis'
          ? 0.05
          : 0) + (inputs.dose >= 100 ? 0.05 : 0)
    : 0;
  const hepaticBoost = inputs ? (inputs.liverDisease ? 0.22 : 0) + (inputs.cyp2c19Status === 'Poor' ? 0.08 : 0) : 0;
  const cardiacBoost = inputs ? (inputs.dose >= 150 ? 0.08 : 0) + (inputs.polypharmacy ? 0.06 : 0) : 0;
  const metabolicBoost = inputs ? (inputs.age >= 65 ? 0.12 : 0) : 0;
  const immuneBoost = inputs ? (inputs.cytokineActivity > 0.5 ? 0.08 : 0) : 0;

  return [
    { organ: 'CNS', risk: clamp(probability + 0.12 + cnsBoost) },
    { organ: 'Cardiac', risk: clamp(probability - 0.18 + cardiacBoost) },
    { organ: 'Hepatic', risk: clamp(probability - 0.24 + hepaticBoost) },
    { organ: 'Gastrointestinal', risk: clamp(probability + 0.16 + giBoost) },
    { organ: 'Metabolic', risk: clamp(probability - 0.16 + metabolicBoost) },
    { organ: 'Immune', risk: clamp(probability - 0.12 + immuneBoost) },
  ];
}

export function generateAdrTimeline(riskScore: number): Array<{ day: number; GI: number; CNS: number }> {
  const round = (v: number) => Number(Math.min(1, Math.max(0, v)).toFixed(3));
  return [
    { day: 0, GI: round(riskScore * 0.6), CNS: round(riskScore * 0.3) },
    { day: 7, GI: round(riskScore * 1.0), CNS: round(riskScore * 0.6) },
    { day: 30, GI: round(riskScore * 0.4), CNS: round(riskScore * 0.9) },
  ];
}

export const PHARMACOGENES = [
  {
    gene: 'CYP2C19',
    relevance: 'Critical',
    phenotype: 'Normal Metabolizer',
    implication: 'Standard dosing recommended; monitor response',
  },
  {
    gene: 'CYP2D6',
    relevance: 'Important',
    phenotype: 'Normal Metabolizer',
    implication: 'No major dose adjustment required',
  },
  {
    gene: 'HTR2A',
    relevance: 'Moderate',
    phenotype: 'Wild-type',
    implication: 'May influence serotonergic ADRs',
  },
  {
    gene: 'SLC6A4',
    relevance: 'Moderate',
    phenotype: 'Long allele (LL)',
    implication: 'Better transporter expression; favorable response',
  },
];

export const GENE_PATHWAY_MAPPINGS = [
  {
    name: 'CYP2C19 — Hepatic Biotransformation',
    description:
      'CYP2C19 is a primary enzyme responsible for hepatic metabolism of sertraline. Reduced enzymatic activity may increase systemic exposure.',
    adrLink:
      'Reduced clearance → Elevated plasma concentration → Enhanced serotonergic signaling → Increased GI, CNS, and QT-related ADR risk.',
  },
  {
    name: 'SLC6A4 — Serotonin Transporter (SERT)',
    description:
      'SLC6A4 encodes the serotonin transporter, the principal pharmacodynamic target of sertraline.',
    adrLink:
      'Altered transporter expression → Modified serotonergic blockade → Variability in therapeutic response and adverse effect susceptibility.',
  },
  {
    name: 'HTR2A — Post-Synaptic Receptor Signaling',
    description:
      'HTR2A encodes the serotonin 2A receptor, influencing downstream signal transduction pathways associated with mood regulation and autonomic control.',
    adrLink:
      'Receptor polymorphisms → Altered neurotransmission dynamics → Changes in mood, sexual function, and gastrointestinal motility.',
  },
];

export const TRANSCRIPTOMIC_PATHWAYS = [
  {
    pathway: 'Serotonergic Neurotransmission',
    status: 'Upregulated',
    meaning: 'Enhanced SERT signaling; increased serotonergic activity',
  },
  {
    pathway: 'Neuroinflammation',
    status: 'Moderately Upregulated',
    meaning: 'Innate immune activation associated with GI/CNS ADR risk',
  },
  {
    pathway: 'Oxidative Stress Response',
    status: 'Downregulated',
    meaning: 'Reduced antioxidant buffering capacity',
  },
  {
    pathway: 'Blood–Brain Barrier Integrity',
    status: 'Slightly Downregulated',
    meaning: 'Potential increase in CNS drug penetration',
  },
];

export const PROTEOMIC_TARGETS = [
  {
    protein: 'SERT (SLC6A4)',
    role: 'Primary serotonin transporter target',
    relevance: 'CNS & GI adverse effects',
  },
  {
    protein: 'HTR2A',
    role: 'Serotonin receptor signaling',
    relevance: 'Sexual dysfunction, insomnia',
  },
  {
    protein: 'Albumin',
    role: 'Drug plasma protein binding',
    relevance: 'Altered free drug fraction',
  },
  {
    protein: 'ABCB1 (P-gp)',
    role: 'Blood–brain barrier efflux transporter',
    relevance: 'Modified CNS drug exposure',
  },
];

export const METABOLOMIC_PROFILE = [
  {
    metabolite: 'Serotonin metabolites',
    direction: '↑',
    clinicalMeaning: 'Increased serotonergic activity',
  },
  {
    metabolite: 'Tryptophan',
    direction: '↓',
    clinicalMeaning: 'Substrate depletion',
  },
  {
    metabolite: 'Kynurenine pathway metabolites',
    direction: '↑',
    clinicalMeaning: 'Possible neuroinflammation',
  },
  {
    metabolite: 'Lipid peroxides',
    direction: '↓',
    clinicalMeaning: 'Reduced oxidative stress',
  },
  {
    metabolite: 'Inflammatory cytokines',
    direction: '↑',
    clinicalMeaning: 'Mild immune activation',
  },
];

export const OMICS_CLUSTERS = [
  {
    name: 'Cluster A — High Inflammatory Profile',
    prevalence: '~25%',
    traits: 'Elevated cytokines and oxidative stress markers',
    adrRisk: 'Higher GI and immune-mediated ADR risk',
    recommendation: 'Enhanced monitoring of inflammatory biomarkers',
  },
  {
    name: 'Cluster B — Normative Molecular Profile',
    prevalence: '~50%',
    traits: 'Balanced transcriptomic and metabolomic signals',
    adrRisk: 'Average ADR risk',
    recommendation: 'Standard monitoring',
  },
  {
    name: 'Cluster C — Impaired Metabolic Clearance',
    prevalence: '~15%',
    traits: 'Reduced detoxification gene activity',
    adrRisk: 'Higher CNS and hepatic ADR risk',
    recommendation: 'Consider lower starting dose',
  },
  {
    name: 'Cluster D — High Responder Phenotype',
    prevalence: '~10%',
    traits: 'Elevated SERT expression and serotonin turnover',
    adrRisk: 'Lower ADR risk, favorable response',
    recommendation: 'Standard dosing appropriate',
  },
];

// Exact data from /data/sertraline_omics_summary.csv
export const OMICS_SUMMARY_ROWS = [
  {
    ppi_node_count: 19566,
    ppi_edge_count: 685870,
    ppi_avg_degree: 70.1083512215067,
  },
];

export const COMMON_ADRS = [
  { adr: 'Nausea/Vomiting', incidence: '18–26%', severity: 'Mild–Moderate', onset: 'Days 1–7' },
  { adr: 'Insomnia/Dizziness', incidence: '10–15%', severity: 'Mild–Moderate', onset: 'Days 1–14' },
  { adr: 'Sexual Dysfunction', incidence: '16–40%', severity: 'Moderate', onset: 'Weeks 2–8' },
  { adr: 'Headache', incidence: '12–18%', severity: 'Mild', onset: 'Days 1–7' },
];

export const SERIOUS_ADRS = [
  { adr: 'Serotonin Syndrome', risk: '<1%', trigger: 'Poly-serotonergic drugs', management: 'Immediate discontinuation' },
  { adr: 'QT Prolongation', risk: '<1%', trigger: 'High dose, interactions', management: 'ECG monitoring' },
  { adr: 'Hyponatremia', risk: '0.5–1.5%', trigger: 'Elderly, SIADH', management: 'Monitor Na⁺' },
  { adr: 'Bleeding Risk', risk: '0.1–0.3%', trigger: 'Platelet inhibition', management: 'Clinical monitoring' },
];

// Real Global Mean |SHAP| feature importance from the trained FAERS LightGBM v2 model
export const GLOBAL_FEATURE_IMPORTANCE = TRAINING_REPORT.globalShapImportance
  .slice(0, 12)
  .map((item) => ({
    feature: item.feature.replace(/_/g, ' '),
    importance: item.meanAbsShap,
  }))
  .reverse();

// =========================================================================
// Contextual Clinical & Research Assistant
// =========================================================================

export const SUGGESTED_QUESTIONS: Record<'Clinician' | 'Researcher', string[]> = {
  Clinician: [
    'What does this prediction mean for my patient?',
    'How confident is the model?',
    'Which side effects should I monitor first?',
    'Is this risk considered high or moderate?',
  ],
  Researcher: [
    'How is the ADR signal score calculated?',
    'Which features contributed most to this prediction?',
    'How should I interpret the SHAP plot?',
    'What are the limitations of this model?',
  ],
};

const GRAPH_REGISTRY: Record<
  string,
  { meaning: string; interpretation: string | Record<string, string> }
> = {
  'ADR Signal Strength': {
    meaning:
      'Represents the calibrated probability of a clinically significant adverse drug reaction signal from the monotone-constrained FAERS LightGBM v2.0 model.',
    interpretation: {
      low: 'P(ADR) < 40% — Risk below decision boundary',
      moderate: '40% ≤ P(ADR) < 65% — Clinically relevant ADR risk',
      high: 'P(ADR) ≥ 65% — Strong ADR signal requiring enhanced vigilance',
    },
  },
  'Organ Risk Radar': {
    meaning:
      'Shows how ADR risk is distributed across physiological systems such as CNS, GI, hepatic, cardiac, metabolic, and immune systems.',
    interpretation:
      'Larger area toward a system indicates higher relative susceptibility to ADRs affecting that organ.',
  },
  'ADR Timeline': {
    meaning:
      'Shows expected temporal pattern of ADR development after starting sertraline.',
    interpretation:
      'Early peaks suggest acute GI ADRs (days 1–7), while delayed rises suggest CNS adaptation effects.',
  },
  'SHAP Explanation': {
    meaning: 'Explains which exact features contributed most to this patient prediction across all 136 LightGBM trees.',
    interpretation: 'Positive (red) bars increase predicted ADR log-odds; negative (blue) bars reduce risk.',
  },
};

const FEATURE_REGISTRY: Record<string, string> = {
  Age: 'Older age increases ADR risk due to reduced clearance and CNS sensitivity.',
  Dose: 'Higher sertraline dose and dose-per-kg increase serotonergic and GI ADR risk.',
  Polypharmacy: 'More concomitant medications increase CYP and serotonergic interaction-related ADRs.',
  'Liver Disease': 'Impaired hepatic clearance increases systemic exposure.',
  Neuroinflammation: 'Elevated neuroinflammation increases CNS ADR susceptibility.',
  'BBB Integrity': 'Lower blood–brain barrier integrity increases CNS sertraline penetration.',
};

function detectIntent(question: string): string {
  const q = question.toLowerCase().trim();
  if (['prediction', 'result', 'what does', 'meaning', 'high or moderate'].some((k) => q.includes(k))) {
    return 'risk';
  }
  if (['confidence', 'sure', 'certainty', 'how sure'].some((k) => q.includes(k))) {
    return 'confidence';
  }
  if (['feature', 'shap', 'why', 'contribute', 'side effect', 'monitor'].some((k) => q.includes(k))) {
    return 'feature';
  }
  if (['graph', 'plot', 'chart', 'radar', 'timeline'].some((k) => q.includes(k))) {
    return 'graph';
  }
  if (['signal', 'score', 'calculated'].some((k) => q.includes(k))) {
    return 'signal';
  }
  if (['limitation', 'caveat', 'ceiling', 'auc'].some((k) => q.includes(k))) {
    return 'limitations';
  }
  return 'general';
}

function detectGraphReference(question: string): string | null {
  const q = question.toLowerCase();
  if (q.includes('radar') || q.includes('organ')) return 'Organ Risk Radar';
  if (q.includes('timeline') || q.includes('time')) return 'ADR Timeline';
  if (q.includes('shap')) return 'SHAP Explanation';
  if (q.includes('signal') || q.includes('strength')) return 'ADR Signal Strength';
  return null;
}

export function explainWithContext(prediction: PredictionResult, question: string): string {
  const intent = detectIntent(question);

  if (intent === 'risk') {
    return (
      `The monotone-constrained FAERS LightGBM v2.0 model predicts an ADR signal strength of ${prediction.signalPercent}%, classified as ` +
      `${prediction.riskLabel}. This represents relative pharmacovigilance risk under cleaned Primary-Suspect FAERS calibration, ` +
      `not a certainty that side effects will occur.`
    );
  }

  if (intent === 'confidence') {
    return (
      `The model confidence is ${prediction.confLabel}. ` +
      `Confidence reflects how far the predicted probability (${prediction.signalPercent}%) is from the calibrated ` +
      `optimal Youden-J decision threshold (50%).`
    );
  }

  if (intent === 'signal') {
    return (
      `The ADR signal score (${prediction.signalScore.toFixed(3)}) is the direct sigmoid probability ` +
      `computed by the ${TRAINING_REPORT.audit.treeCount}-tree monotone-constrained LightGBM v2.0 model ` +
      `(raw log-odds f(x) = ${prediction.rawLogOdds.toFixed(3)}, held-out FAERS AUC = ${TRAINING_REPORT.validation.primary.auc.toFixed(3)}).`
    );
  }

  if (intent === 'limitations') {
    return (
      'Key model limitations:\n' +
      `• Trained on ${TRAINING_REPORT.audit.cleanSampleCount} cleaned Primary-Suspect FDA FAERS adult reports (2015–2026) with held-out AUC ${TRAINING_REPORT.validation.primary.auc.toFixed(3)} and 5-fold CV AUC ${TRAINING_REPORT.crossValidation.aucMean.toFixed(3)}\n` +
      '• Spontaneous reporting data lacks true population denominators and medication adherence logs\n' +
      '• Multi-omics and pharmacogenomic features are phenoconversion-derived proxies rather than direct patient genotyping\n' +
      '• Underpowered for ultra-rare ADRs (<1% incidence); research & decision-support tool only.'
    );
  }

  if (intent === 'feature') {
    let explanation = 'Top TreeSHAP attributions for this patient:\n';
    for (const e of prediction.explanations.slice(0, 6)) {
      explanation += `${e}\n`;
    }
    explanation += '\nActive clinical & biological modifiers:\n';
    for (const r of prediction.riskReasons) {
      explanation += `• ${r}\n`;
    }
    explanation += '\nFeature context:\n';
    for (const [fname, fdesc] of Object.entries(FEATURE_REGISTRY)) {
      explanation += `• ${fname}: ${fdesc}\n`;
    }
    return explanation.trim();
  }

  if (intent === 'graph') {
    const graphName = detectGraphReference(question);
    if (graphName && graphName in GRAPH_REGISTRY) {
      const g = GRAPH_REGISTRY[graphName];
      let text = `${graphName}\n\n${g.meaning}\n\n`;
      if (typeof g.interpretation === 'string') {
        text += g.interpretation;
      } else {
        for (const [k, v] of Object.entries(g.interpretation)) {
          text += `• ${k.charAt(0).toUpperCase() + k.slice(1)}: ${v}\n`;
        }
      }
      return text.trim();
    }
    return (
      'This visualization summarizes aspects of ADR risk. ' +
      'You can ask specifically about the radar plot, timeline, SHAP explanation, or signal strength.'
    );
  }

  return (
    'I can explain the prediction, confidence, features, SHAP plots, limitations, ' +
    'and risk visualizations. Try asking about one of these.'
  );
}
