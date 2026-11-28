export type SexOption = 'Female' | 'Male' | 'Other';
export type DoseOption = 25 | 50 | 100 | 150;
export type LevelOption = 'Low' | 'Normal' | 'High';
export type MicrobiomeOption = 'Healthy' | 'Moderate Dysbiosis' | 'Severe Dysbiosis';
export type CypPhenotype = 'Poor' | 'Intermediate' | 'Normal' | 'Ultra-rapid';

export interface PatientInputs {
  age: number;
  sex: SexOption;
  weight: number;
  dose: DoseOption;
  concomitantDrugCount: number;
  polypharmacy: boolean;
  liverDisease: boolean;
  sertProtein: LevelOption;
  pGpActivity: LevelOption;
  gutMicrobiome: MicrobiomeOption;
  epigeneticSilencing: number;
  neuroinflammation: number;
  oxidativeStress: number;
  bbbIntegrity: number;
  cytokineActivity: number;
  cyp2c19Status: CypPhenotype;
  cyp2d6Status: CypPhenotype;
  sertExpression: LevelOption;
}

export interface ShapFeatureContribution {
  feature: string;
  value: number;
  shapValue: number;
}

export interface PredictionResult {
  baseProb: number;
  rawLogOdds: number;
  expectedValue: number;
  signalScore: number;
  signalPercent: number;
  riskLabel: string;
  riskTone: 'risk-high' | 'risk-moderate' | 'risk-low';
  confLabel: 'High confidence' | 'Moderate confidence' | 'Low confidence';
  confidenceValue: number;
  riskReasons: string[];
  shapContributions: ShapFeatureContribution[];
  explanations: string[];
  featureVector: Record<string, number>;
}

export interface PredictionHistoryRecord {
  id: number;
  age: number;
  sex: SexOption;
  dose: DoseOption;
  polypharmacy: number;
  liver_disease: number;
  sert_protein: LevelOption;
  p_gp_activity: LevelOption;
  gut_microbiome: MicrobiomeOption;
  epigenetic_silencing: number;
  adr_score: number;
  confidence: number;
  timestamp: string;
}

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
}

export type TabId =
  | 'risk-overview'
  | 'genomics'
  | 'omics-features'
  | 'adr-evidence'
  | 'performance-shap'
  | 'model-explanation'
  | 'background'
  | 'prediction-history'
  | 'ai-assistant';
