import { useState } from 'react';
import { motion } from 'framer-motion';
import { ArrowUpDown } from 'lucide-react';
import {
  ResponsiveContainer, ScatterChart, Scatter, XAxis, YAxis, CartesianGrid, Tooltip,
  RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis, BarChart, Bar, Cell, Legend
} from 'recharts';
import DemoNotice from '../components/common/DemoNotice';
import { modelBenchmarks } from '../services/demo';

const EXTENDED = [
  ...modelBenchmarks,
  { name: 'VGG-16',            accuracy: 79.8, f1: 0.773, latencyMs: 55,  params: '138M', flops: '30.9G', task: 'Action Recognition',  dataset: 'JUCricket',   architecture: 'VGG-16 fine-tuned' },
  { name: 'InceptionV3',       accuracy: 81.2, f1: 0.789, latencyMs: 48,  params: '23M',  flops: '11.4G', task: 'Action Recognition',  dataset: 'JUCricket',   architecture: 'InceptionV3 fine-tuned' },
  { name: 'DenseNet121',       accuracy: 83.4, f1: 0.814, latencyMs: 42,  params: '8M',   flops: '5.7G',  task: 'Action Recognition',  dataset: 'JUCricket',   architecture: 'DenseNet121' },
  { name: 'Swin-ViT',          accuracy: 86.1, f1: 0.843, latencyMs: 94,  params: '88M',  flops: '47G',   task: 'Action Recognition',  dataset: 'JUCricket',   architecture: 'Swin Transformer Base' },
];

type SortKey = 'accuracy' | 'f1' | 'latencyMs' | 'params';

const COLORS = ['#34D87E','#5EADF5','#F5C842','#F0614A','#B57CF5','#34D8D8','#F5A034','#D87E34'];

export default function AlgorithmComparison() {
  const [sortKey, setSortKey] = useState<SortKey>('accuracy');
  const [taskFilter, setTaskFilter] = useState('All');
  const [selectedNames, setSelectedNames] = useState<Set<string>>(new Set(['CricNet (Proposed)', 'MobileNetV2 + BiLSTM', 'TimeSformer', 'I3D']));

  const tasks = ['All', ...Array.from(new Set(EXTENDED.map(m => m.task)))];
  const filtered = EXTENDED
    .filter(m => taskFilter === 'All' || m.task === taskFilter)
    .sort((a, b) => sortKey === 'latencyMs' ? a[sortKey] - b[sortKey] : (b[sortKey] as number) - (a[sortKey] as number));

  const selected = EXTENDED.filter(m => selectedNames.has(m.name));

  const toggleSelect = (name: string) => {
    const s = new Set(selectedNames);
    if (s.has(name)) { if (s.size > 1) s.delete(name); } else s.add(name);
    setSelectedNames(s);
  };

  const parseM = (p: string) => parseFloat(p.replace(/[^0-9.]/g, '')) * (p.includes('M') ? 1 : 0.001);

  const radarMetrics = ['Accuracy', 'F1 × 100', 'Speed', 'Efficiency'];
  const radarData = radarMetrics.map(m => {
    const obj: Record<string, number | string> = { metric: m };
    selected.forEach(s => {
      if (m === 'Accuracy') obj[s.name] = s.accuracy;
      else if (m === 'F1 × 100') obj[s.name] = s.f1 * 100;
      else if (m === 'Speed') obj[s.name] = Math.max(0, 100 - s.latencyMs / 2);
      else obj[s.name] = Math.max(0, 100 - parseM(s.params));
    });
    return obj;
  });

  const cols: { key: SortKey | 'name' | 'architecture' | 'task'; label: string }[] = [
    { key: 'name', label: 'Model' },
    { key: 'accuracy', label: 'Acc (%)' },
    { key: 'f1', label: 'F1' },
    { key: 'latencyMs', label: 'ms' },
    { key: 'params', label: 'Params' },
    { key: 'task', label: 'Task' },
  ];

  return (
    <div className="flex-1 overflow-y-auto p-6 space-y-5">
      <DemoNotice message="Benchmarks from JUCricket and CricShot10k papers. Latency measured on a single A100 GPU with batch=1." />

      {/* Accuracy vs Latency scatter */}
      <div className="card p-5">
        <h3 className="font-heading font-semibold text-sm text-fg mb-4">Accuracy vs Latency</h3>
        <ResponsiveContainer width="100%" height={260}>
          <ScatterChart margin={{ top: 10, right: 10, bottom: 10, left: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#2B3A55" />
            <XAxis dataKey="latencyMs" type="number" name="Latency (ms)" label={{ value:'Latency (ms)', fill:'#7A90B4',fontSize:10,position:'insideBottom',offset:-4 }} tick={{ fill:'#7A90B4',fontSize:10 }} />
            <YAxis dataKey="accuracy" type="number" name="Accuracy (%)" domain={[75,95]} tick={{ fill:'#7A90B4',fontSize:10 }} />
            <Tooltip cursor={{ strokeDasharray: '3 3' }} contentStyle={{ background:'#1C2438',border:'1px solid #2B3A55',borderRadius:8,fontSize:11 }}
              content={({ payload }) => {
                if (!payload?.length) return null;
                const d = payload[0].payload as typeof EXTENDED[0];
                return (
                  <div className="bg-surface border border-border rounded-lg p-3 text-xs">
                    <p className="font-semibold text-fg">{d.name}</p>
                    <p className="text-muted mt-0.5">{d.accuracy}% acc · {d.latencyMs}ms · {d.params}</p>
                    <p className="text-muted">{d.dataset}</p>
                  </div>
                );
              }}
            />
            <Scatter data={EXTENDED} fill="#34D87E">
              {EXTENDED.map((m, i) => (
                <Cell key={m.name} fill={m.isProposed ? '#F5C842' : m.isProduction ? '#5EADF5' : COLORS[i % COLORS.length]} />
              ))}
            </Scatter>
          </ScatterChart>
        </ResponsiveContainer>
        <div className="flex gap-4 text-xs text-muted mt-1">
          <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-gold inline-block" /> Proposed</span>
          <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-sky inline-block" /> Production</span>
          <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-pitch inline-block" /> Other</span>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Radar */}
        <div className="card p-5">
          <h3 className="font-heading font-semibold text-sm text-fg mb-3">Multi-Metric Radar</h3>
          <p className="text-muted text-xs mb-3">Select up to 6 models to compare. Click table rows to toggle.</p>
          <ResponsiveContainer width="100%" height={220}>
            <RadarChart data={radarData}>
              <PolarGrid stroke="#2B3A55" />
              <PolarAngleAxis dataKey="metric" tick={{ fill:'#7A90B4',fontSize:11 }} />
              <PolarRadiusAxis domain={[0,100]} tick={false} />
              {selected.map((m, i) => (
                <Radar key={m.name} dataKey={m.name} stroke={COLORS[i % COLORS.length]} fill={COLORS[i % COLORS.length]} fillOpacity={0.12} />
              ))}
              <Legend formatter={v => <span className="text-xs text-muted">{v}</span>} />
            </RadarChart>
          </ResponsiveContainer>
        </div>

        {/* Accuracy bar */}
        <div className="card p-5">
          <h3 className="font-heading font-semibold text-sm text-fg mb-3">Accuracy Ranking</h3>
          <ResponsiveContainer width="100%" height={250}>
            <BarChart data={[...EXTENDED].sort((a,b) => b.accuracy - a.accuracy)} layout="vertical" margin={{ left: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#2B3A55" />
              <XAxis type="number" domain={[75,95]} tick={{ fill:'#7A90B4',fontSize:10 }} />
              <YAxis type="category" dataKey="name" width={150} tick={{ fill:'#7A90B4',fontSize:9 }} />
              <Tooltip contentStyle={{ background:'#1C2438',border:'1px solid #2B3A55',borderRadius:8,fontSize:11 }} />
              <Bar dataKey="accuracy" radius={[0,4,4,0]}>
                {[...EXTENDED].sort((a,b) => b.accuracy - a.accuracy).map((m, i) => (
                  <Cell key={m.name} fill={m.isProposed ? '#F5C842' : m.isProduction ? '#5EADF5' : COLORS[i % COLORS.length]} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Detailed table */}
      <div className="card p-5">
        <div className="flex items-center gap-3 mb-4 flex-wrap">
          <h3 className="font-heading font-semibold text-sm text-fg">Full Benchmark Table</h3>
          <div className="flex gap-1 ml-auto">
            {tasks.map(t => (
              <button key={t} onClick={() => setTaskFilter(t)}
                className={`px-2.5 py-1 rounded-lg text-xs font-medium transition-all ${taskFilter === t ? 'bg-pitch/10 text-pitch border border-pitch/20' : 'text-muted hover:bg-surface2 border border-border'}`}>
                {t}
              </button>
            ))}
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-border">
                <th className="text-left py-2 px-2 w-4" />
                {cols.map(c => (
                  <th key={c.key} onClick={() => c.key !== 'name' && c.key !== 'architecture' && c.key !== 'task' && setSortKey(c.key as SortKey)}
                    className={`text-left py-2 px-3 text-xs text-muted font-medium ${c.key !== 'name' && c.key !== 'architecture' && c.key !== 'task' ? 'cursor-pointer hover:text-fg' : ''} ${sortKey === c.key ? 'text-fg' : ''}`}>
                    <span className="flex items-center gap-1">{c.label}{sortKey === c.key && <ArrowUpDown size={10} />}</span>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {filtered.map((m, i) => {
                const sel = selectedNames.has(m.name);
                return (
                  <motion.tr key={m.name} layout
                    onClick={() => toggleSelect(m.name)}
                    className={`border-b border-border/40 cursor-pointer transition-colors ${sel ? 'bg-pitch/5' : 'hover:bg-surface2'}`}>
                    <td className="py-2.5 px-2">
                      <div className="w-3 h-3 rounded-sm border-2 flex items-center justify-center" style={{ borderColor: sel ? COLORS[Array.from(selectedNames).indexOf(m.name) % COLORS.length] : '#2B3A55', background: sel ? COLORS[Array.from(selectedNames).indexOf(m.name) % COLORS.length] + '30' : 'transparent' }}>
                        {sel && <div className="w-1.5 h-1.5 rounded-sm" style={{ background: COLORS[Array.from(selectedNames).indexOf(m.name) % COLORS.length] }} />}
                      </div>
                    </td>
                    <td className="py-2.5 px-3">
                      <span className="font-medium text-fg">{m.name}</span>
                      {m.isProposed && <span className="ml-2 badge border-gold/30 text-gold bg-gold/5">Proposed</span>}
                      {m.isProduction && <span className="ml-2 badge border-sky/30 text-sky bg-sky/5">Production</span>}
                    </td>
                    <td className="py-2.5 px-3"><span className={m.accuracy >= 88 ? 'text-pitch font-semibold' : 'text-fg'}>{m.accuracy}%</span></td>
                    <td className="py-2.5 px-3 text-fg">{m.f1}</td>
                    <td className="py-2.5 px-3 text-muted">{m.latencyMs}ms</td>
                    <td className="py-2.5 px-3 text-muted">{m.params}</td>
                    <td className="py-2.5 px-3 text-muted text-xs">{m.task}</td>
                  </motion.tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
