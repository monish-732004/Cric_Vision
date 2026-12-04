import { useState } from 'react';
import { motion } from 'framer-motion';
import { Server, Cpu, Database, Bell, Eye, RefreshCw, CheckCircle, XCircle } from 'lucide-react';
import DemoNotice from '../components/common/DemoNotice';

const ARCHS = ['EfficientNetV2-S + GRU', 'MobileNetV2 + BiLSTM', 'ResNet50 + LSTM', 'TimeSformer', 'ViT-B/16', 'Swin-ViT'];
const TASKS = ['Shot Classification', 'Action Recognition', 'Quality Assessment', 'Delivery Classification'];

function Section({ title, icon: Icon, children }: { title: string; icon: React.ElementType; children: React.ReactNode }) {
  return (
    <div className="card p-5">
      <div className="flex items-center gap-2 mb-4 pb-3 border-b border-border">
        <Icon size={14} className="text-pitch" />
        <h3 className="font-heading font-semibold text-sm text-fg">{title}</h3>
      </div>
      <div className="space-y-4">{children}</div>
    </div>
  );
}

function Toggle({ label, sub, value, onChange }: { label: string; sub?: string; value: boolean; onChange: (v: boolean) => void }) {
  return (
    <div className="flex items-center justify-between">
      <div>
        <p className="text-sm text-fg">{label}</p>
        {sub && <p className="text-xs text-muted">{sub}</p>}
      </div>
      <button onClick={() => onChange(!value)}
        className={`w-10 h-5 rounded-full transition-colors relative ${value ? 'bg-pitch' : 'bg-surface2 border border-border'}`}>
        <motion.div animate={{ x: value ? 20 : 2 }} className="w-3.5 h-3.5 rounded-full bg-bg absolute top-0.5" />
      </button>
    </div>
  );
}

function TextInput({ label, value, onChange, placeholder }: { label: string; value: string; onChange: (v: string) => void; placeholder?: string }) {
  return (
    <div>
      <label className="section-label block mb-1.5">{label}</label>
      <input value={value} onChange={e => onChange(e.target.value)} placeholder={placeholder}
        className="w-full bg-surface2 border border-border rounded-lg px-3 py-2 text-fg text-sm focus:outline-none focus:border-pitch/50 placeholder:text-muted" />
    </div>
  );
}

export default function Settings() {
  const [apiUrl, setApiUrl] = useState('http://localhost:8000');
  const [streamlitUrl, setStreamlitUrl] = useState('http://localhost:8501');
  const [apiStatus, setApiStatus] = useState<'idle'|'ok'|'err'>('idle');
  const [modelArch, setModelArch] = useState(ARCHS[0]);
  const [task, setTask] = useState(TASKS[0]);
  const [device, setDevice] = useState('cpu');
  const [thresh, setThresh] = useState('0.5');
  const [notifs, setNotifs] = useState(true);
  const [autoAnalyse, setAutoAnalyse] = useState(false);
  const [skeleton, setSkeleton] = useState(true);
  const [darkMode, setDarkMode] = useState(true);
  const [checking, setChecking] = useState(false);

  const checkApi = async () => {
    setChecking(true); setApiStatus('idle');
    await new Promise(r => setTimeout(r, 800));
    setApiStatus('err'); setChecking(false); // demo: always offline
  };

  return (
    <div className="flex-1 overflow-y-auto p-6 space-y-5 max-w-3xl">
      <DemoNotice message="These settings are persisted in localStorage only. Integrate with backend config API for team-wide settings." />

      <Section title="API & Backend" icon={Server}>
        <TextInput label="FastAPI Backend URL" value={apiUrl} onChange={setApiUrl} placeholder="http://localhost:8000" />
        <TextInput label="Streamlit App URL" value={streamlitUrl} onChange={setStreamlitUrl} placeholder="http://localhost:8501" />
        <div className="flex items-center gap-3">
          <button onClick={checkApi} disabled={checking} className="btn-secondary flex items-center gap-2">
            {checking ? <RefreshCw size={12} className="animate-spin" /> : <Server size={12} />}
            Test Connection
          </button>
          {apiStatus === 'ok' && <span className="flex items-center gap-1 text-pitch text-xs"><CheckCircle size={12} /> Connected</span>}
          {apiStatus === 'err' && <span className="flex items-center gap-1 text-ball text-xs"><XCircle size={12} /> Offline (Demo mode active)</span>}
        </div>
      </Section>

      <Section title="Model Configuration" icon={Cpu}>
        <div>
          <label className="section-label block mb-1.5">Default Architecture</label>
          <select value={modelArch} onChange={e => setModelArch(e.target.value)}
            className="w-full bg-surface2 border border-border rounded-lg px-3 py-2 text-fg text-sm focus:outline-none focus:border-pitch/50">
            {ARCHS.map(a => <option key={a}>{a}</option>)}
          </select>
        </div>
        <div>
          <label className="section-label block mb-1.5">Task</label>
          <select value={task} onChange={e => setTask(e.target.value)}
            className="w-full bg-surface2 border border-border rounded-lg px-3 py-2 text-fg text-sm focus:outline-none focus:border-pitch/50">
            {TASKS.map(t => <option key={t}>{t}</option>)}
          </select>
        </div>
        <div>
          <label className="section-label block mb-1.5">Inference Device</label>
          <div className="flex gap-2">
            {['cpu','cuda','mps'].map(d => (
              <button key={d} onClick={() => setDevice(d)}
                className={`px-4 py-1.5 rounded-lg text-xs font-medium border transition-all ${device === d ? 'bg-pitch/10 text-pitch border-pitch/20' : 'text-muted border-border hover:bg-surface2'}`}>
                {d.toUpperCase()}
              </button>
            ))}
          </div>
        </div>
        <TextInput label="Confidence Threshold" value={thresh} onChange={setThresh} placeholder="0.5" />
      </Section>

      <Section title="Datasets" icon={Database}>
        {[
          { name: 'JUCricket', path: 'data/JUCricket/', status: true },
          { name: 'CricShot10k', path: 'data/CricShot10k/', status: true },
          { name: 'Bowl Release Challenge', path: 'data/Bowl Release Challenge/', status: true },
          { name: 'UJ AQA CricketVision', path: 'data/UJ AQA CricketVision/', status: true },
        ].map(d => (
          <div key={d.name} className="flex items-center justify-between p-3 rounded-lg bg-surface2 border border-border">
            <div>
              <p className="text-sm text-fg font-medium">{d.name}</p>
              <p className="text-xs text-muted font-mono">{d.path}</p>
            </div>
            <span className={`flex items-center gap-1 text-xs ${d.status ? 'text-pitch' : 'text-muted'}`}>
              {d.status ? <CheckCircle size={12} /> : <XCircle size={12} />}
              {d.status ? 'Loaded' : 'Not found'}
            </span>
          </div>
        ))}
      </Section>

      <Section title="Notifications" icon={Bell}>
        <Toggle label="Analysis complete alerts" sub="Desktop notification when pipeline finishes" value={notifs} onChange={setNotifs} />
        <Toggle label="Auto-analyse on upload" sub="Immediately run analysis when a file is dropped" value={autoAnalyse} onChange={setAutoAnalyse} />
      </Section>

      <Section title="Display" icon={Eye}>
        <Toggle label="Show skeleton overlay by default" sub="Draw pose keypoints on video frames" value={skeleton} onChange={setSkeleton} />
        <Toggle label="Dark mode" sub="CricVision dark theme" value={darkMode} onChange={setDarkMode} />
      </Section>

      <div className="flex gap-3">
        <button className="btn-primary">Save Settings</button>
        <button className="btn-secondary">Reset to Defaults</button>
      </div>
    </div>
  );
}
