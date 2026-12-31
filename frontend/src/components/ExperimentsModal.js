import React, { useCallback, useEffect, useState } from 'react';
import { CloseIcon } from './Icons';
import { loadSchema } from '../settingsApi';
import ExperimentTab from './experiments/ExperimentTab';
import MonitorTab from './experiments/MonitorTab';
import QuestionsTab from './experiments/QuestionsTab';
import ResultsTab from './experiments/ResultsTab';

const TABS = [
  ['questions', 'questions'],
  ['experiment', 'experiment'],
  ['results', 'results'],
  ['monitor', 'monitor'],
];

// Measure the agent and try other settings: the questions it is graded on, experiments that run them under different
// settings and score the result against cost and time, and how it has been doing in ordinary use.
function ExperimentsModal({ chatId, onClose, onApplied, initialTab }) {
  const [tab, setTab] = useState(initialTab || 'questions');
  const [schema, setSchema] = useState(null);
  const [selected, setSelected] = useState(null);
  const [questionCount, setQuestionCount] = useState(null);

  useEffect(() => { loadSchema().then(setSchema).catch(() => {}); }, []);
  useEffect(() => {
    const onKey = (e) => { if (e.key === 'Escape') onClose(); };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [onClose]);

  const started = useCallback((id) => { setSelected(id); setTab('results'); }, []);

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card settings-card" role="dialog" aria-label="experiments" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h2>experiments</h2>
          <button className="modal-close" onClick={onClose} aria-label="close"><CloseIcon /></button>
        </div>
        <div className="settings-tabs" role="tablist" aria-label="experiment sections">
          {TABS.map(([key, label]) => (
            <button key={key} type="button" role="tab" aria-selected={tab === key} className={`settings-tab ${tab === key ? 'on' : ''}`} onClick={() => setTab(key)}>
              {label}{key === 'questions' && questionCount ? <span className="settings-tab-count">{questionCount}</span> : null}
            </button>
          ))}
        </div>
        <div className="modal-body settings-body">
          {tab === 'questions' && <QuestionsTab chatId={chatId} onCount={setQuestionCount} />}
          {tab === 'experiment' && <ExperimentTab chatId={chatId} schema={schema} onStarted={started} />}
          {tab === 'results' && <ResultsTab chatId={chatId} selectedId={selected} onSelect={setSelected} onApplied={onApplied} />}
          {tab === 'monitor' && <MonitorTab chatId={chatId} />}
        </div>
      </div>
    </div>
  );
}

export default ExperimentsModal;
