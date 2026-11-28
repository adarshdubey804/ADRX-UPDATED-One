import React, { useState } from 'react';
import { ChevronDown, ChevronRight, X } from 'lucide-react';
import {
  CypPhenotype,
  DoseOption,
  LevelOption,
  MicrobiomeOption,
  PatientInputs,
  SexOption,
} from '../lib/types';
import { EXPECTED_FEATURES, TRAINING_REPORT, TREE_COUNT } from '../lib/lgbmEngine';

interface SidebarProps {
  inputs: PatientInputs;
  onChange: (next: PatientInputs) => void;
  showRawValues: boolean;
  onToggleRawValues: (val: boolean) => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

interface ExpanderProps {
  title: string;
  defaultOpen?: boolean;
  children: React.ReactNode;
}

const Expander: React.FC<ExpanderProps> = ({ title, defaultOpen = false, children }) => {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="border border-slate-200 rounded-lg bg-white overflow-hidden">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="w-full flex items-center justify-between px-3 py-2.5 text-left text-sm font-semibold text-slate-900 hover:bg-slate-50 transition-colors cursor-pointer"
      >
        <span>{title}</span>
        {open ? (
          <ChevronDown className="w-4 h-4 text-slate-500" />
        ) : (
          <ChevronRight className="w-4 h-4 text-slate-500" />
        )}
      </button>
      {open && <div className="px-3 pb-3 pt-1 space-y-3 border-t border-slate-100">{children}</div>}
    </div>
  );
};

export const Sidebar: React.FC<SidebarProps> = ({
  inputs,
  onChange,
  showRawValues,
  onToggleRawValues,
  mobileOpen,
  onCloseMobile,
}) => {
  const trainedDate = TRAINING_REPORT.trainedAt.slice(0, 10);

  const update = <K extends keyof PatientInputs>(key: K, value: PatientInputs[K]) => {
    onChange({ ...inputs, [key]: value });
  };

  const handlePolypharmacyToggle = (checked: boolean) => {
    onChange({
      ...inputs,
      polypharmacy: checked,
      concomitantDrugCount: checked
        ? Math.max(3, inputs.concomitantDrugCount)
        : Math.min(2, inputs.concomitantDrugCount),
    });
  };

  const handleDrugCountChange = (val: number) => {
    const clamped = Math.max(1, Math.min(15, val || 1));
    onChange({
      ...inputs,
      concomitantDrugCount: clamped,
      polypharmacy: clamped >= 3,
    });
  };

  const content = (
    <div className="p-4 space-y-4 text-sm">
      <div className="flex items-center justify-between lg:hidden pb-2 border-b border-slate-200">
        <span className="font-bold text-slate-900">Patient &amp; Omics Inputs</span>
        <button
          type="button"
          onClick={onCloseMobile}
          className="p-1 rounded hover:bg-slate-100 text-slate-600 cursor-pointer"
          aria-label="Close sidebar"
        >
          <X className="w-5 h-5" />
        </button>
      </div>

      {/* Show raw omics values checkbox */}
      <label className="flex items-center gap-2.5 cursor-pointer select-none font-semibold text-slate-900">
        <input
          type="checkbox"
          checked={showRawValues}
          onChange={(e) => onToggleRawValues(e.target.checked)}
          className="w-4 h-4 rounded border-slate-300 accent-slate-900"
        />
        <span>Show raw omics values</span>
      </label>

      {/* Patient Details Expander */}
      <Expander title="Patient Details" defaultOpen={true}>
        <div>
          <label className="block text-xs font-semibold text-slate-900 mb-1">Age (years)</label>
          <input
            type="number"
            min={18}
            max={90}
            value={inputs.age}
            onChange={(e) => {
              const val = Math.max(18, Math.min(90, Number(e.target.value) || 18));
              update('age', val);
            }}
            className="w-full px-2.5 py-1.5 text-sm border border-slate-300 rounded-md bg-white text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-900/20"
          />
        </div>

        <div>
          <label className="block text-xs font-semibold text-slate-900 mb-1">Sex</label>
          <select
            value={inputs.sex}
            onChange={(e) => update('sex', e.target.value as SexOption)}
            className="w-full px-2.5 py-1.5 text-sm border border-slate-300 rounded-md bg-white text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-900/20"
          >
            <option value="Female">Female</option>
            <option value="Male">Male</option>
            <option value="Other">Other</option>
          </select>
        </div>

        <div>
          <label className="block text-xs font-semibold text-slate-900 mb-1">Weight (kg)</label>
          <input
            type="number"
            min={30}
            max={150}
            value={inputs.weight}
            onChange={(e) => {
              const val = Math.max(30, Math.min(150, Number(e.target.value) || 30));
              update('weight', val);
            }}
            className="w-full px-2.5 py-1.5 text-sm border border-slate-300 rounded-md bg-white text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-900/20"
          />
        </div>

        <div>
          <label className="block text-xs font-semibold text-slate-900 mb-1">
            Sertraline Dose (mg/day)
          </label>
          <select
            value={inputs.dose}
            onChange={(e) => update('dose', Number(e.target.value) as DoseOption)}
            className="w-full px-2.5 py-1.5 text-sm border border-slate-300 rounded-md bg-white text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-900/20"
          >
            <option value={25}>25</option>
            <option value={50}>50</option>
            <option value={100}>100</option>
            <option value={150}>150</option>
          </select>
        </div>

        <div>
          <div className="flex justify-between text-xs font-semibold text-slate-900 mb-1">
            <label>Concomitant Medications</label>
            <span className="font-mono">{inputs.concomitantDrugCount}</span>
          </div>
          <input
            type="range"
            min={1}
            max={15}
            step={1}
            value={inputs.concomitantDrugCount}
            onChange={(e) => handleDrugCountChange(Number(e.target.value))}
            className="w-full"
          />
        </div>

        <label className="flex items-center gap-2.5 cursor-pointer select-none text-xs font-semibold text-slate-900">
          <input
            type="checkbox"
            checked={inputs.polypharmacy}
            onChange={(e) => handlePolypharmacyToggle(e.target.checked)}
            className="w-4 h-4 rounded border-slate-300 accent-slate-900"
          />
          <span>On ≥3 concomitant drugs</span>
        </label>

        <label className="flex items-center gap-2.5 cursor-pointer select-none text-xs font-semibold text-slate-900">
          <input
            type="checkbox"
            checked={inputs.liverDisease}
            onChange={(e) => update('liverDisease', e.target.checked)}
            className="w-4 h-4 rounded border-slate-300 accent-slate-900"
          />
          <span>Known liver disease</span>
        </label>
      </Expander>

      {/* Model Info Card */}
      <div className="rounded-lg bg-slate-50 border border-slate-200 border-l-4 border-l-slate-900 p-3 text-xs text-slate-700 space-y-1">
        <div>
          <strong className="text-slate-900">Model:</strong> LightGBM v2.0 (Monotone)
        </div>
        <div>
          <strong className="text-slate-900">Cohort:</strong> {TRAINING_REPORT.audit.cleanSampleCount} Clean PS-FAERS
        </div>
        <div>
          <strong className="text-slate-900">Active Features:</strong> {EXPECTED_FEATURES.length} ({TREE_COUNT} trees)
        </div>
        <div>
          <strong className="text-slate-900">Held-out AUC:</strong>{' '}
          <span className="font-mono font-semibold text-slate-900">
            {TRAINING_REPORT.validation.primary.auc.toFixed(3)}
          </span>
        </div>
        <div>
          <strong className="text-slate-900">Trained:</strong> {trainedDate}
        </div>
      </div>

      {/* Patient Omics (Optional) */}
      <div className="pt-2 space-y-3">
        <h3 className="text-base font-bold text-slate-900">Patient Omics (Optional)</h3>

        <Expander title="Proteomics">
          <div>
            <label className="block text-xs font-semibold text-slate-900 mb-1">
              SERT Protein Availability
            </label>
            <select
              value={inputs.sertProtein}
              onChange={(e) => update('sertProtein', e.target.value as LevelOption)}
              className="w-full px-2.5 py-1.5 text-sm border border-slate-300 rounded-md bg-white text-slate-900"
            >
              <option value="Low">Low</option>
              <option value="Normal">Normal</option>
              <option value="High">High</option>
            </select>
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-900 mb-1">
              P-glycoprotein (ABCB1) Activity
            </label>
            <select
              value={inputs.pGpActivity}
              onChange={(e) => update('pGpActivity', e.target.value as LevelOption)}
              className="w-full px-2.5 py-1.5 text-sm border border-slate-300 rounded-md bg-white text-slate-900"
            >
              <option value="Low">Low</option>
              <option value="Normal">Normal</option>
              <option value="High">High</option>
            </select>
          </div>
        </Expander>

        <Expander title="Gut Microbiome">
          <div>
            <label className="block text-xs font-semibold text-slate-900 mb-1">
              Gut Microbiome Balance
            </label>
            <select
              value={inputs.gutMicrobiome}
              onChange={(e) => update('gutMicrobiome', e.target.value as MicrobiomeOption)}
              className="w-full px-2.5 py-1.5 text-sm border border-slate-300 rounded-md bg-white text-slate-900"
            >
              <option value="Healthy">Healthy</option>
              <option value="Moderate Dysbiosis">Moderate Dysbiosis</option>
              <option value="Severe Dysbiosis">Severe Dysbiosis</option>
            </select>
          </div>
        </Expander>

        <Expander title="Epigenomics">
          <div>
            <div className="flex justify-between text-xs font-semibold text-slate-900 mb-1">
              <label>Epigenetic Silencing Index</label>
              <span className="font-mono">{inputs.epigeneticSilencing.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={inputs.epigeneticSilencing}
              onChange={(e) => update('epigeneticSilencing', parseFloat(e.target.value))}
              className="w-full"
            />
          </div>
        </Expander>

        {/* Omics Sliders */}
        <div className="space-y-3 pt-1">
          {[
            { key: 'neuroinflammation' as const, label: 'Neuroinflammation' },
            { key: 'oxidativeStress' as const, label: 'Oxidative Stress' },
            { key: 'bbbIntegrity' as const, label: 'Blood–Brain Barrier Integrity' },
            { key: 'cytokineActivity' as const, label: 'Cytokine Activation' },
          ].map(({ key, label }) => (
            <div key={key}>
              <div className="flex justify-between text-xs font-semibold text-slate-900 mb-1">
                <label>{label}</label>
                <span className="font-mono">{inputs[key].toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={-2.0}
                max={2.0}
                step={0.1}
                value={inputs[key]}
                onChange={(e) => update(key, parseFloat(e.target.value))}
                className="w-full"
              />
            </div>
          ))}
        </div>

        {/* Pharmacogenomics */}
        <div className="space-y-3 pt-2 border-t border-slate-200">
          <div>
            <label className="block text-xs font-semibold text-slate-900 mb-1">
              CYP2C19 phenotype
            </label>
            <select
              value={inputs.cyp2c19Status}
              onChange={(e) => update('cyp2c19Status', e.target.value as CypPhenotype)}
              className="w-full px-2.5 py-1.5 text-sm border border-slate-300 rounded-md bg-white text-slate-900"
            >
              <option value="Poor">Poor</option>
              <option value="Intermediate">Intermediate</option>
              <option value="Normal">Normal</option>
              <option value="Ultra-rapid">Ultra-rapid</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-semibold text-slate-900 mb-1">
              CYP2D6 phenotype
            </label>
            <select
              value={inputs.cyp2d6Status}
              onChange={(e) => update('cyp2d6Status', e.target.value as CypPhenotype)}
              className="w-full px-2.5 py-1.5 text-sm border border-slate-300 rounded-md bg-white text-slate-900"
            >
              <option value="Poor">Poor</option>
              <option value="Intermediate">Intermediate</option>
              <option value="Normal">Normal</option>
              <option value="Ultra-rapid">Ultra-rapid</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-semibold text-slate-900 mb-1">
              SERT (SLC6A4 expression)
            </label>
            <select
              value={inputs.sertExpression}
              onChange={(e) => update('sertExpression', e.target.value as LevelOption)}
              className="w-full px-2.5 py-1.5 text-sm border border-slate-300 rounded-md bg-white text-slate-900"
            >
              <option value="Low">Low</option>
              <option value="Normal">Normal</option>
              <option value="High">High</option>
            </select>
          </div>
        </div>
      </div>
    </div>
  );

  return (
    <>
      <aside className="hidden lg:block w-80 shrink-0 bg-white border-r border-slate-200 min-h-screen sticky top-0 max-h-screen overflow-y-auto">
        {content}
      </aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div className="fixed inset-0 bg-slate-900/40" onClick={onCloseMobile} />
          <aside className="relative z-10 w-80 max-w-[85vw] bg-white border-r border-slate-200 h-full overflow-y-auto shadow-xl">
            {content}
          </aside>
        </div>
      )}
    </>
  );
};
