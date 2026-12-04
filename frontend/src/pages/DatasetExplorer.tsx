import { useState } from 'react';
import { motion } from 'framer-motion';
import { Search, Database, Tag, CheckCircle, Clock } from 'lucide-react';
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Cell } from 'recharts';
import DemoNotice from '../components/common/DemoNotice';

const DATASETS = [
  {
    name: 'JUCricket',
    clips: null, frames: 15728, classes: 17,
    status: 'active',
    path: 'data/JUCricket/',
    description: 'Multi-class cricket action recognition benchmark. Task A: 4-class role (batsman/bowler/fielder/umpire). Task B: fine-grained action (up to 14 sub-classes per role). Compiled from broadcast footage.',
    tags: ['Classification', 'Pose', 'Image', 'Benchmark'],
    splits: { train: 12582, val: 1573, test: 1573 },
    paper: 'JUCricket: A Large-Scale Cricket Action Recognition Benchmark',
    archs: ['ResNet50','DenseNet121','EfficientNetB0','MobileNetV2','ViT-B/16','Swin-ViT','Xception','VGG-16','InceptionV3'],
  },
  {
    name: 'CricShot10k',
    clips: 10086, frames: null, classes: 15,
    status: 'active',
    path: 'data/CricShot10k/',
    description: 'Video dataset for batting shot classification. 15 shot classes recorded with standardized protocol. Best model: EfficientNetV2-S + GRU(128), 89% accuracy (IEEE Access 2026). Includes YOLO crop pipeline.',
    tags: ['Video', 'Classification', 'Batting', 'Temporal'],
    splits: { train: 8069, val: 1008, test: 1009 },
    paper: 'CricShot10k: A Large-Scale Video Dataset for Cricket Shot Classification',
    archs: ['EfficientNetV2-S + GRU', 'MobileNetV2 + LSTM', 'ResNet50 + LSTM'],
  },
  {
    name: 'Bowl Release Challenge',
    clips: 65, frames: null, classes: 8,
    status: 'active',
    path: 'data/Bowl Release Challenge/',
    description: '65 annotated bowling release videos for delivery classification. Covers Outswing, Inswing, Off Spin, Leg Spin, Yorker, Bouncer, Slower Ball, and Seam Straight.',
    tags: ['Video', 'Bowling', 'Annotated', 'Small-Scale'],
    splits: { train: 52, val: 7, test: 6 },
    paper: null,
    archs: ['CNN-LSTM', 'TimeSformer'],
  },
  {
    name: 'UJ AQA CricketVision',
    clips: 8540, frames: null, classes: 5,
    status: 'active',
    path: 'data/UJ AQA CricketVision/',
    description: 'Action Quality Assessment dataset. I3D autoencoder + LSTM regression scoring 5 body parts (Head, Shoulder, Hand, Hip, Feet) on 1–9 scale. Spearman rank correlation 0.84.',
    tags: ['AQA', 'Pose', 'Regression', 'Coaching'],
    splits: { train: 6832, val: 854, test: 854 },
    paper: 'CricketVision: Automated Batting Technique Assessment via Pose Kinematics',
    archs: ['I3D Autoencoder + LSTM', 'PoseQLSTM (ours)'],
  },
];

const CLASS_DIST = [
  { name: 'Cover Drive', count: 820 }, { name: 'Pull', count: 740 }, { name: 'Flick', count: 680 },
  { name: 'Square Cut', count: 640 }, { name: 'Sweep', count: 590 }, { name: 'Straight Drive', count: 550 },
  { name: 'Defensive', count: 610 }, { name: 'Reverse Sweep', count: 420 }, { name: 'Loft', count: 380 },
  { name: 'Hook', count: 350 }, { name: 'Glance', count: 330 }, { name: 'Scoop', count: 290 },
  { name: 'Paddle', count: 270 }, { name: 'Drive Off', count: 310 }, { name: 'Cut Off', count: 310 },
];

export default function DatasetExplorer() {
  const [search, setSearch] = useState('');
  const [active, setActive] = useState(DATASETS[0]);
  const [tagFilter, setTagFilter] = useState<string | null>(null);

  const allTags = Array.from(new Set(DATASETS.flatMap(d => d.tags)));
  const filtered = DATASETS.filter(d => {
    const q = search.toLowerCase();
    const matchSearch = !q || d.name.toLowerCase().includes(q) || d.description.toLowerCase().includes(q) || d.tags.some(t => t.toLowerCase().includes(q));
    const matchTag = !tagFilter || d.tags.includes(tagFilter);
    return matchSearch && matchTag;
  });

  const total = active.frames ?? (active.clips ? active.clips * 300 : 0);

  return (
    <div className="flex-1 overflow-y-auto p-6 space-y-5">
      <DemoNotice message="Dataset stats are sourced from paper metadata and local file inspection. Connect to backend for live file counts." />

      {/* Search + tags */}
      <div className="flex gap-3 flex-wrap items-center">
        <div className="relative flex-1 min-w-[200px]">
          <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-muted" />
          <input value={search} onChange={e => setSearch(e.target.value)} placeholder="Search datasets…"
            className="w-full bg-surface2 border border-border rounded-lg pl-8 pr-3 py-2 text-fg text-sm focus:outline-none focus:border-pitch/50 placeholder:text-muted" />
        </div>
        <div className="flex gap-1.5 flex-wrap">
          <button onClick={() => setTagFilter(null)}
            className={`px-2.5 py-1 rounded-lg text-xs font-medium transition-all ${!tagFilter ? 'bg-pitch/10 text-pitch border border-pitch/20' : 'text-muted hover:bg-surface2 border border-border'}`}>
            All
          </button>
          {allTags.map(t => (
            <button key={t} onClick={() => setTagFilter(t === tagFilter ? null : t)}
              className={`px-2.5 py-1 rounded-lg text-xs font-medium transition-all ${tagFilter === t ? 'bg-sky/10 text-sky border border-sky/20' : 'text-muted hover:bg-surface2 border border-border'}`}>
              {t}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-5">
        {/* Dataset list */}
        <div className="space-y-2">
          {filtered.map(d => (
            <motion.div key={d.name} layout
              onClick={() => setActive(d)}
              className={`card p-4 cursor-pointer transition-all hover:border-pitch/20 ${active.name === d.name ? 'border-pitch/30 bg-pitch/5' : ''}`}>
              <div className="flex items-start gap-3">
                <div className={`w-9 h-9 rounded-lg flex items-center justify-center flex-shrink-0 ${d.status === 'active' ? 'bg-pitch/10 border border-pitch/20' : 'bg-gold/10 border border-gold/20'}`}>
                  <Database size={14} className={d.status === 'active' ? 'text-pitch' : 'text-gold'} />
                </div>
                <div className="flex-1 min-w-0">
                  <div className="flex items-center gap-2">
                    <p className="font-heading font-semibold text-sm text-fg">{d.name}</p>
                    {d.status === 'active' ? <CheckCircle size={11} className="text-pitch" /> : <Clock size={11} className="text-gold" />}
                  </div>
                  <p className="text-muted text-xs mt-0.5 line-clamp-2">{d.description}</p>
                  <div className="flex gap-1 mt-2 flex-wrap">
                    {d.tags.slice(0,3).map(t => (
                      <span key={t} className="badge text-[10px]"><Tag size={8} />{t}</span>
                    ))}
                  </div>
                </div>
              </div>
            </motion.div>
          ))}
          {filtered.length === 0 && <p className="text-muted text-sm text-center py-8">No datasets match your search.</p>}
        </div>

        {/* Detail panel */}
        <div className="xl:col-span-2 space-y-4">
          <div className="card p-5">
            <div className="flex items-start justify-between gap-4 flex-wrap">
              <div>
                <h2 className="font-heading font-bold text-xl text-fg">{active.name}</h2>
                <p className="text-muted text-xs mt-1 font-mono">{active.path}</p>
              </div>
              <div className="flex gap-3">
                {active.clips && <div className="text-center"><div className="font-heading font-bold text-lg text-pitch">{active.clips.toLocaleString()}</div><div className="text-[10px] text-muted">clips</div></div>}
                {active.frames && <div className="text-center"><div className="font-heading font-bold text-lg text-sky">{active.frames.toLocaleString()}</div><div className="text-[10px] text-muted">frames</div></div>}
                <div className="text-center"><div className="font-heading font-bold text-lg text-gold">{active.classes}</div><div className="text-[10px] text-muted">classes</div></div>
              </div>
            </div>
            <p className="text-muted text-sm mt-3 leading-relaxed">{active.description}</p>
            {active.paper && <p className="text-sky text-xs mt-2">📄 {active.paper}</p>}
            <div className="flex gap-1.5 mt-3 flex-wrap">
              {active.tags.map(t => <span key={t} className="badge"><Tag size={8} />{t}</span>)}
            </div>
          </div>

          {/* Splits */}
          <div className="card p-5">
            <p className="section-label mb-3">Train / Val / Test Split</p>
            <div className="grid grid-cols-3 gap-3">
              {Object.entries(active.splits).map(([k, v]) => {
                const clr = k === 'train' ? '#34D87E' : k === 'val' ? '#5EADF5' : '#F5C842';
                const pct = Math.round(v / (active.splits.train + active.splits.val + active.splits.test) * 100);
                return (
                  <div key={k} className="p-3 rounded-lg bg-surface2 text-center border border-border">
                    <div className="font-heading font-bold text-xl" style={{ color: clr }}>{v.toLocaleString()}</div>
                    <div className="text-xs text-muted capitalize mt-0.5">{k} ({pct}%)</div>
                    <div className="mt-2 h-1 bg-surface rounded-full overflow-hidden">
                      <div className="h-full rounded-full" style={{ width: `${pct}%`, background: clr }} />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Architectures */}
          <div className="card p-5">
            <p className="section-label mb-3">Supported Architectures</p>
            <div className="flex flex-wrap gap-2">
              {active.archs.map(a => (
                <span key={a} className="px-2.5 py-1 rounded-lg bg-surface2 border border-border text-xs text-fg font-mono">{a}</span>
              ))}
            </div>
          </div>

          {/* Class distribution for CricShot10k */}
          {active.name === 'CricShot10k' && (
            <div className="card p-5">
              <p className="section-label mb-3">Shot Class Distribution</p>
              <ResponsiveContainer width="100%" height={200}>
                <BarChart data={CLASS_DIST} margin={{ left: -10 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#2B3A55" />
                  <XAxis dataKey="name" tick={{ fill:'#7A90B4',fontSize:8 }} interval={0} angle={-35} textAnchor="end" height={60} />
                  <YAxis tick={{ fill:'#7A90B4',fontSize:10 }} />
                  <Tooltip contentStyle={{ background:'#1C2438',border:'1px solid #2B3A55',borderRadius:8,fontSize:11 }} />
                  <Bar dataKey="count" radius={[3,3,0,0]}>
                    {CLASS_DIST.map((_, i) => <Cell key={i} fill={`hsl(${148 + i * 15},65%,${42 + i}%)`} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
