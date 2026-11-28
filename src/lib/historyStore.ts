import { PatientInputs, PredictionHistoryRecord, PredictionResult } from './types';

const STORAGE_KEY = 'adrx_prediction_history_v1';

// In-memory fallback when localStorage is unavailable (e.g. sandboxed iframe)
let memoryStore: PredictionHistoryRecord[] = [];

export function loadPredictionHistory(): PredictionHistoryRecord[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [...memoryStore];
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      memoryStore = parsed;
      return [...parsed];
    }
  } catch {
    // Fallback to memory store
  }
  return [...memoryStore];
}

export function savePredictionRecord(
  inputs: PatientInputs,
  prediction: PredictionResult
): PredictionHistoryRecord[] {
  const existing = loadPredictionHistory();
  const nextId = existing.length > 0 ? Math.max(...existing.map((r) => r.id)) + 1 : 1;

  const newRecord: PredictionHistoryRecord = {
    id: nextId,
    age: inputs.age,
    sex: inputs.sex,
    dose: inputs.dose,
    polypharmacy: inputs.polypharmacy ? 1 : 0,
    liver_disease: inputs.liverDisease ? 1 : 0,
    sert_protein: inputs.sertProtein,
    p_gp_activity: inputs.pGpActivity,
    gut_microbiome: inputs.gutMicrobiome,
    epigenetic_silencing: Number(inputs.epigeneticSilencing.toFixed(2)),
    adr_score: Number(prediction.signalScore.toFixed(3)),
    confidence: Number(prediction.confidenceValue.toFixed(3)),
    timestamp: new Date().toISOString().replace('T', ' ').slice(0, 19),
  };

  const updated = [newRecord, ...existing];
  memoryStore = updated;

  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
  } catch {
    // Ignore storage quota / sandbox issues
  }

  return updated;
}

export function clearPredictionHistory(): PredictionHistoryRecord[] {
  memoryStore = [];
  try {
    window.localStorage.removeItem(STORAGE_KEY);
  } catch {
    // Ignore
  }
  return [];
}
