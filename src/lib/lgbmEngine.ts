import modelData from '../data/lgbmModel.json';
import reportData from '../data/trainingReport.json';
import {
  CypPhenotype,
  LevelOption,
  MicrobiomeOption,
  PatientInputs,
  ShapFeatureContribution,
} from './types';

interface LgbmTree {
  index: number;
  num_leaves: number;
  num_cat: number;
  split_feature: number[];
  split_gain: number[];
  threshold: number[];
  decision_type: number[];
  left_child: number[];
  right_child: number[];
  leaf_value: number[];
  leaf_weight: number[];
  leaf_count: number[];
  internal_value: number[];
  internal_weight: number[];
  internal_count: number[];
  shrinkage: number;
}

interface LgbmModel {
  version?: string;
  trainedAt?: string;
  dataSource?: string;
  selectedConfig?: string;
  objective: string;
  sigmoid: number;
  optimalThreshold?: number;
  feature_names: string[];
  trees: LgbmTree[];
}

export interface TrainingReport {
  trainedAt: string;
  dataSource: string;
  selectedConfig: string;
  hyperparameters: {
    learningRate: number;
    maxDepth: number;
    maxLeaves: number;
    minChildSamples: number;
    regLambda: number;
    regAlpha: number;
    subsample: number;
    colsampleByTree: number;
  };
  audit: {
    rawFetched: number;
    duplicatesRemoved: number;
    pediatricOrInvalidAgeDropped: number;
    unknownSexDropped: number;
    missingSertralineEntryDropped: number;
    nonPrimarySuspectDropped: number;
    confoundingNonAdrDropped: number;
    directDoseExtracted: number;
    doseImputed: number;
    weightObserved: number;
    weightImputed: number;
    cleanSampleCount: number;
    seriousCount: number;
    nonSeriousCount: number;
    leakyFeaturesExcluded: string[];
    constantFeaturesPruned: number;
    monotoneConstraintsEnforced: boolean;
    trainSize: number;
    valSize: number;
    activeFeatureCount: number;
    treeCount: number;
  };
  crossValidation: {
    folds: number;
    aucMean: number;
    aucStd: number;
    prAucMean: number;
    brierMean: number;
    foldAucs: number[];
  };
  validation: {
    primary: {
      name: string;
      auc: number;
      prAuc: number;
      rocPoints: Array<{ fpr: number; tpr: number }>;
      metricsAt05: {
        threshold: number;
        confusionMatrix: { tn: number; fp: number; fn: number; tp: number };
        accuracy: number;
        sensitivity: number;
        specificity: number;
        precision: number;
        f1: number;
        brierScore: number;
      };
      metricsAtOptimal: {
        threshold: number;
        confusionMatrix: { tn: number; fp: number; fn: number; tp: number };
        accuracy: number;
        sensitivity: number;
        specificity: number;
        precision: number;
        f1: number;
        brierScore: number;
      };
    };
    baseline: {
      name: string;
      auc: number;
      prAuc: number;
      brierScore: number;
      accuracy: number;
      treeCount: number;
    };
    previousLegacyAuc: number;
  };
  globalShapImportance: Array<{ feature: string; meanAbsShap: number }>;
  faersOrganRates: Record<string, number>;
}

const model = modelData as LgbmModel;
export const TRAINING_REPORT = reportData as TrainingReport;

export const EXPECTED_FEATURES: string[] = model.feature_names;
export const TREE_COUNT: number = model.trees.length;
export const MODEL_VERSION: string = model.version || '2.0-faers-clean';

const CYP_MAP: Record<CypPhenotype, number> = {
  Poor: 0.25,
  Intermediate: 0.5,
  Normal: 1.0,
  'Ultra-rapid': 1.5,
};

const SERT_EXP_MAP: Record<LevelOption, number> = {
  Low: 0.5,
  Normal: 1.0,
  High: 2.0,
};

const SERT_PROT_MAP: Record<LevelOption, number> = {
  Low: 0.5,
  Normal: 1.0,
  High: 1.5,
};

const PGP_MAP: Record<LevelOption, number> = {
  Low: 0.5,
  Normal: 1.0,
  High: 1.5,
};

const GUT_MAP: Record<MicrobiomeOption, number> = {
  Healthy: 0.0,
  'Moderate Dysbiosis': 1.0,
  'Severe Dysbiosis': 2.0,
};

/**
 * Builds the exact 26-feature inference vector aligned with the cleaned
 * Primary-Suspect FDA FAERS LightGBM v2.0 model.
 */
export function buildFeatureVector(inputs: PatientInputs): {
  vector: number[];
  featureMap: Record<string, number>;
} {
  const cyp2c19 = CYP_MAP[inputs.cyp2c19Status];
  const cyp2d6 = CYP_MAP[inputs.cyp2d6Status];
  const sertExp = SERT_EXP_MAP[inputs.sertExpression];
  const sertProt = SERT_PROT_MAP[inputs.sertProtein];
  const pGp = PGP_MAP[inputs.pGpActivity];
  const gutDysbiosis = GUT_MAP[inputs.gutMicrobiome];

  const weightKg = Math.max(30, inputs.weight);
  const dosePerKg = inputs.dose / weightKg;
  const elderlyFlag = inputs.age >= 65 ? 1 : 0;
  const concomitantDrugCount = Math.max(1, inputs.concomitantDrugCount);
  const polyFlag = inputs.polypharmacy || concomitantDrugCount >= 3 ? 1 : 0;
  const liverFlag = inputs.liverDisease ? 1 : 0;
  const femaleFlag = inputs.sex === 'Female' ? 1 : 0;

  // Mechanistic interaction features matching exact training formulas in scripts/clean_and_train_faers.mjs
  const metabolicOverload =
    Math.log1p(inputs.dose) * (1 / (cyp2c19 + 0.1)) * (1 + polyFlag);
  const cnsAdrRisk =
    (inputs.neuroinflammation + 2.2) *
    (1 / Math.max(0.25, inputs.bbbIntegrity + 2.2)) *
    5.1 *
    (1 / pGp);
  const giImmuneAdr =
    (inputs.cytokineActivity + 2.0) *
    (inputs.oxidativeStress + 2.0) *
    (1 + 0.35 * gutDysbiosis);
  const ageDoseInteraction = (inputs.age / 50) * (inputs.dose / 50);
  const hepaticClearanceBurden =
    (1 + liverFlag * 1.5) * (inputs.dose / 50) * (1 / (cyp2c19 + 0.2));
  const serotonergicLoad =
    (inputs.dose / 50) * sertExp * (1 + 0.5 * (polyFlag ? 1 : 0));

  const featureMap: Record<string, number> = {
    age: inputs.age,
    female: femaleFlag,
    weight_kg: Number(weightKg.toFixed(1)),
    dose_mg: inputs.dose,
    dose_per_kg: Number(dosePerKg.toFixed(4)),
    elderly_flag: elderlyFlag,
    polypharmacy_flag: polyFlag,
    concomitant_drug_count: concomitantDrugCount,
    liver_disease_flag: liverFlag,
    cyp2c19_activity_score: cyp2c19,
    cyp2d6_activity_score: cyp2d6,
    sert_expression_score: sertExp,
    sert_protein_score: sertProt,
    p_gp_activity_score: pGp,
    gut_microbiome_dysbiosis: gutDysbiosis,
    epigenetic_silencing_index: Number(inputs.epigeneticSilencing.toFixed(3)),
    neuroinflammation_score: Number(inputs.neuroinflammation.toFixed(3)),
    oxidative_stress_score: Number(inputs.oxidativeStress.toFixed(3)),
    bbb_integrity_score: Number(inputs.bbbIntegrity.toFixed(3)),
    cytokine_activation_score: Number(inputs.cytokineActivity.toFixed(3)),
    metabolic_overload_score: Number(metabolicOverload.toFixed(4)),
    cns_adr_risk_score: Number(cnsAdrRisk.toFixed(4)),
    gi_immune_adr_score: Number(giImmuneAdr.toFixed(4)),
    age_dose_interaction: Number(ageDoseInteraction.toFixed(4)),
    hepatic_clearance_burden: Number(hepaticClearanceBurden.toFixed(4)),
    serotonergic_load_score: Number(serotonergicLoad.toFixed(4)),
  };

  const vector = EXPECTED_FEATURES.map((name) => featureMap[name] ?? 0.0);
  return { vector, featureMap };
}

/**
 * Evaluates a single LightGBM decision tree on feature vector x.
 */
function evalTree(tree: LgbmTree, x: number[]): number {
  if (tree.split_feature.length === 0) return tree.leaf_value[0] ?? 0;
  let node = 0;
  while (node >= 0) {
    const featIdx = tree.split_feature[node];
    const thresh = tree.threshold[node];
    const val = x[featIdx];
    node = val <= thresh ? tree.left_child[node] : tree.right_child[node];
  }
  const leafIdx = -node - 1;
  return tree.leaf_value[leafIdx];
}

/**
 * Exact LightGBM binary probability prediction across all trained trees.
 */
export function predictLgbm(x: number[]): { rawLogOdds: number; probability: number } {
  let raw = 0;
  for (const tree of model.trees) {
    raw += evalTree(tree, x);
  }
  const probability = 1 / (1 + Math.exp(-model.sigmoid * raw));
  return { rawLogOdds: raw, probability };
}

// =========================================================================
// Exact TreeSHAP (Lundberg et al., Nature Machine Intelligence 2020)
// Path-dependent exact Shapley values across all trained LightGBM trees
// =========================================================================

interface PathElem {
  d: number;
  z: number;
  o: number;
  w: number;
}

function extendPath(m: PathElem[], pz: number, po: number, pi: number): PathElem[] {
  const l = m.length;
  const next: PathElem[] = m.map((e) => ({ ...e }));
  next.push({ d: pi, z: pz, o: po, w: l === 0 ? 1.0 : 0.0 });

  for (let i = l - 1; i >= 0; i--) {
    next[i + 1].w += (po * next[i].w * (i + 1)) / (l + 1);
    next[i].w = (pz * next[i].w * (l - i)) / (l + 1);
  }
  return next;
}

function unwindPath(m: PathElem[], i: number): PathElem[] {
  const l = m.length - 1;
  let n = m[l].w;
  const res: PathElem[] = m.slice(0, l).map((e) => ({ ...e }));

  if (m[i].o !== 0) {
    for (let j = l - 1; j >= 0; j--) {
      const t = res[j].w;
      res[j].w = (n * (l + 1)) / ((j + 1) * m[i].o);
      n = t - (res[j].w * m[i].z * (l - j)) / (l + 1);
    }
  } else {
    for (let j = l - 1; j >= 0; j--) {
      res[j].w = (res[j].w * (l + 1)) / (m[i].z * (l - j));
    }
  }

  for (let j = i; j < l; j++) {
    res[j].d = m[j + 1].d;
    res[j].z = m[j + 1].z;
    res[j].o = m[j + 1].o;
  }
  return res;
}

function unwoundPathSum(m: PathElem[], i: number): number {
  const l = m.length - 1;
  let total = 0;
  if (m[i].o !== 0) {
    let n = m[l].w;
    for (let j = l - 1; j >= 0; j--) {
      const tmp = (n * (l + 1)) / ((j + 1) * m[i].o);
      total += tmp;
      n = m[j].w - (tmp * m[i].z * (l - j)) / (l + 1);
    }
  } else {
    for (let j = l - 1; j >= 0; j--) {
      total += (m[j].w * (l + 1)) / (m[i].z * (l - j));
    }
  }
  return total;
}

function getNodeCover(tree: LgbmTree, node: number): number {
  return node < 0 ? tree.leaf_count[-node - 1] : tree.internal_count[node];
}

function computeTreeExpectedValue(tree: LgbmTree): number {
  let weightedSum = 0;
  let totalCount = 0;
  for (let i = 0; i < tree.leaf_value.length; i++) {
    weightedSum += tree.leaf_value[i] * tree.leaf_count[i];
    totalCount += tree.leaf_count[i];
  }
  return totalCount > 0 ? weightedSum / totalCount : 0;
}

function treeShapRecurse(
  tree: LgbmTree,
  x: number[],
  node: number,
  m: PathElem[],
  pz: number,
  po: number,
  pi: number,
  phi: Float64Array
): void {
  const extended = extendPath(m, pz, po, pi);

  if (node < 0) {
    const leafVal = tree.leaf_value[-node - 1];
    for (let i = 1; i < extended.length; i++) {
      const w = unwoundPathSum(extended, i);
      phi[extended[i].d] += w * (extended[i].o - extended[i].z) * leafVal;
    }
    return;
  }

  const featIdx = tree.split_feature[node];
  const thresh = tree.threshold[node];
  const left = tree.left_child[node];
  const right = tree.right_child[node];

  const hot = x[featIdx] <= thresh ? left : right;
  const cold = x[featIdx] <= thresh ? right : left;

  let iz = 1.0;
  let io = 1.0;
  let currentPath = extended;

  const existingIdx = currentPath.findIndex((e, idx) => idx > 0 && e.d === featIdx);
  if (existingIdx !== -1) {
    iz = currentPath[existingIdx].z;
    io = currentPath[existingIdx].o;
    currentPath = unwindPath(currentPath, existingIdx);
  }

  const nodeCover = getNodeCover(tree, node);
  const hotCover = getNodeCover(tree, hot);
  const coldCover = getNodeCover(tree, cold);

  treeShapRecurse(tree, x, hot, currentPath, (iz * hotCover) / nodeCover, io, featIdx, phi);
  treeShapRecurse(tree, x, cold, currentPath, (iz * coldCover) / nodeCover, 0.0, featIdx, phi);
}

/**
 * Computes exact TreeSHAP values for a patient feature vector across all trained trees.
 */
export function computeTreeShap(x: number[]): {
  expectedValue: number;
  shapValues: number[];
  contributions: ShapFeatureContribution[];
} {
  const phi = new Float64Array(EXPECTED_FEATURES.length);
  let expectedValue = 0;

  for (const tree of model.trees) {
    expectedValue += computeTreeExpectedValue(tree);
    if (tree.split_feature.length > 0) {
      treeShapRecurse(tree, x, 0, [], 1.0, 1.0, -1, phi);
    }
  }

  const shapValues = Array.from(phi);
  const contributions: ShapFeatureContribution[] = EXPECTED_FEATURES.map((feature, idx) => ({
    feature,
    value: x[idx],
    shapValue: shapValues[idx],
  })).sort((a, b) => Math.abs(b.shapValue) - Math.abs(a.shapValue));

  return { expectedValue, shapValues, contributions };
}

export function shapToNaturalLanguage(
  contributions: ShapFeatureContribution[],
  topK = 6
): string[] {
  const nonZero = contributions.filter((c) => Math.abs(c.shapValue) > 1e-4);
  const selected = (nonZero.length >= topK ? nonZero : contributions).slice(0, topK);

  return selected.map((c) => {
    const direction = c.shapValue >= 0 ? 'increases' : 'reduces';
    const formattedVal = Number.isInteger(c.value) ? String(c.value) : c.value.toFixed(2);
    return `• ${c.feature.replace(/_/g, ' ')} (${formattedVal}) ${direction} the predicted ADR risk (SHAP: ${c.shapValue >= 0 ? '+' : ''}${c.shapValue.toFixed(4)})`;
  });
}
