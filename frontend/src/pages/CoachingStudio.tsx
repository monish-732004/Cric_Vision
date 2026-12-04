import { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { Upload, Play, Download, CheckCircle, XCircle, Minus } from 'lucide-react';
import {
  ResponsiveContainer, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis
} from 'recharts';
import DemoNotice from '../components/common/DemoNotice';
import { demoCoachingResult } from '../services/demo';

const PHASES = ['Setup / Guard', 'Backlift', 'Downswing + Contact', 'Follow-Through'];
const BODY_PARTS = ['Head','Shoulder','Hand','Hip','Feet'];

export default function CoachingStudio() {
  const [proFile, setProFile] = useState<File | null>(null);
  const [stuFile, setStuFile] = useState<File | null>(null);
  const [proUrl, setProUrl] = useState('');
  const [stuUrl, setStuUrl] = useState('');
  const [analysed, setAnalysed] = useState(false);
  const [loading, setLoading] = useState(false);
  const [activePhase, setActivePhase] = useState(0);
  const [activeTab, setActiveTab] = useState<'adopt'|'good'|'skip'>('adopt');

  const res = demoCoachingResult;

  const runAnalysis = async () => {
    if (!stuFile) return;
    setLoading(true);
    await new Promise(r => setTimeout(r, 2000));
    setAnalysed(true); setLoading(false);
  };

  const scoreColor = (s: number) => s >= 80 ? '#34D87E' : s >= 60 ? '#F5C842' : '#F0614A';

  const radarData = BODY_PARTS.map(p => ({
    part: p,
    pro: res.bodyPartScores[p].pro,
    student: res.bodyPartScores[p].student,
  }));

  return (
    <div className="flex-1 overflow-y-auto p-6 space-y-5">
      <DemoNotice message="Connect to Streamlit backend API for live analysis. Demo results shown after clicking 'Run Analysis'." />

      {/* Video upload row */}
      <div className="grid grid-cols-2 gap-4">
        {[
          { label: 'Professional / Reference', file: proFile, url: proUrl, set: setProFile, setUrl: setProUrl, color: 'pitch', id: 'pro' },
          { label: 'Student', file: stuFile, url: stuUrl, set: setStuFile, setUrl: setStuUrl, color: 'ball', id: 'stu' },
        ].map(({ label, file: f, url, set, setUrl, color, id }) => (
          <div key={id} className="card overflow-hidden">
            <div className="px-4 py-2.5 border-b border-border">
              <span className="font-heading font-semibold text-sm" style={{ color: color === 'pitch' ? '#34D87E' : '#F0614A' }}>
                {label}
              </span>
            </div>
            {!url ? (
              <div
                className="p-8 flex flex-col items-center gap-3 cursor-pointer hover:bg-surface2 transition-colors"
                onClick={() => document.getElementById(`${id}-input`)?.click()}
                onDrop={e => { e.preventDefault(); const fi = e.dataTransfer.files[0]; if (fi) { set(fi); setUrl(URL.createObjectURL(fi)); }}}
                onDragOver={e => e.preventDefault()}
              >
                <div className="w-12 h-12 rounded-full flex items-center justify-center" style={{ background: `${color === 'pitch' ? '#34D87E' : '#F0614A'}15`, border: `1px solid ${color === 'pitch' ? '#34D87E' : '#F0614A'}30` }}>
                  <Upload size={18} style={{ color: color === 'pitch' ? '#34D87E' : '#F0614A' }} />
                </div>
                <p className="text-sm text-muted">Drop video or click to browse</p>
                <input id={`${id}-input`} type="file" accept="video/*" className="hidden"
                  onChange={e => { const fi = e.target.files?.[0]; if (fi) { set(fi); setUrl(URL.createObjectURL(fi)); }}} />
              </div>
            ) : (
              <video src={url} controls className="w-full max-h-[220px] bg-black object-contain" playsInline />
            )}
          </div>
        ))}
      </div>

      {/* Analyse button */}
      {stuFile && !analysed && (
        <button onClick={runAnalysis} disabled={loading} className="btn-primary w-full justify-center">
          {loading ? <span className="animate-spin">⏳</span> : <Play size={14} />}
          {loading ? 'Running Coaching Analysis…' : 'Run Coaching Analysis'}
        </button>
      )}

      <AnimatePresence>
      {(analysed || (!proFile && !stuFile)) && (
        <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="space-y-5">
          {!analysed && <DemoNotice message="Showing demo coaching results — upload videos and run analysis for real output." />}

          {/* Overall score */}
          <div className="card p-6">
            <div className="flex items-center gap-6 flex-wrap">
              <div>
                <p className="section-label mb-1">Overall Similarity</p>
                <span className="font-heading font-bold text-5xl" style={{ color: scoreColor(res.overallScore) }}>
                  {res.overallScore}%
                </span>
                <p className="text-muted text-sm mt-1">{res.verdict}</p>
              </div>
              <div className="flex gap-6 text-sm text-muted">
                <div><p className="text-xs mb-0.5">DTW Distance</p><p className="font-medium text-fg">{res.dtwDistance.toFixed(1)}</p></div>
                <div><p className="text-xs mb-0.5">Alignment</p><p className="font-medium text-fg">{(res.alignmentRatio * 100).toFixed(0)}%</p></div>
                {res.releaseFrame != null && (
                  <div><p className="text-xs mb-0.5">Release Frame</p><p className="font-medium text-fg">{res.releaseFrame}</p></div>
                )}
              </div>
              {res.deliveryType ? (
                <span className="ml-auto self-start px-3 py-1 rounded-full text-xs font-semibold border"
                  style={{ background: 'rgba(240,97,74,0.12)', borderColor: 'rgba(240,97,74,0.35)', color: '#F0614A' }}>
                  🎳 {res.deliveryType.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase())}
                </span>
              ) : (
                <p className="text-muted text-xs ml-auto self-start">Delivery classification unavailable</p>
              )}
            </div>
          </div>

          {/* Phase tabs */}
          <div className="card p-5">
            <div className="flex gap-1 mb-4 flex-wrap">
              {PHASES.map((p, i) => (
                <button key={p} onClick={() => setActivePhase(i)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${activePhase === i ? 'bg-pitch/10 text-pitch border border-pitch/20' : 'text-muted hover:text-fg hover:bg-surface2'}`}>
                  {p}
                  <span className="ml-2 font-bold" style={{ color: scoreColor(res.phaseScores[i].score) }}>
                    {res.phaseScores[i].score}%
                  </span>
                </button>
              ))}
            </div>
            <div className="grid grid-cols-4 gap-3">
              {res.phaseScores.map((ph, i) => (
                <div key={ph.phase} className={`p-3 rounded-lg border text-center transition-all ${i === activePhase ? 'border-pitch/30 bg-pitch/5' : 'border-border bg-surface2'}`}>
                  <div className="font-heading font-bold text-2xl" style={{ color: scoreColor(ph.score) }}>{ph.score}%</div>
                  <div className="text-xs text-muted mt-1">{ph.phase}</div>
                </div>
              ))}
            </div>
          </div>

          {/* Body part quality + joint angles */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="card p-5">
              <h3 className="font-heading font-semibold text-sm text-fg mb-3">Body Part Quality (AQA)</h3>
              <ResponsiveContainer width="100%" height={220}>
                <RadarChart data={radarData}>
                  <PolarGrid stroke="#2B3A55" />
                  <PolarAngleAxis dataKey="part" tick={{ fill: '#7A90B4', fontSize: 11 }} />
                  <PolarRadiusAxis domain={[0, 10]} tick={false} />
                  <Radar dataKey="pro"     stroke="#34D87E" fill="#34D87E" fillOpacity={0.15} name="Pro" />
                  <Radar dataKey="student" stroke="#F0614A" fill="#F0614A" fillOpacity={0.1}  name="Student" strokeDasharray="4 2" />
                </RadarChart>
              </ResponsiveContainer>
              <div className="grid grid-cols-5 gap-1 mt-3">
                {BODY_PARTS.map(p => {
                  const d = res.bodyPartScores[p];
                  const clr = d.grade === 'A' ? '#34D87E' : d.grade === 'B' ? '#5EADF5' : d.grade === 'C' ? '#F5C842' : '#F0614A';
                  return (
                    <div key={p} className="text-center p-1.5 rounded border" style={{ borderColor: `${clr}30`, background: `${clr}08` }}>
                      <div className="font-heading font-bold text-base" style={{ color: clr }}>{d.grade}</div>
                      <div className="text-[10px] text-muted">{p}</div>
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="card p-5">
              <h3 className="font-heading font-semibold text-sm text-fg mb-3">Joint Angles</h3>
              <ResponsiveContainer width="100%" height={260}>
                <LineChart data={res.jointAngles[0].pro.map((v, i) => ({ frame: i, proElbow: v, stuElbow: res.jointAngles[0].student[i], proKnee: res.jointAngles[1].pro[i], stuKnee: res.jointAngles[1].student[i] }))}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#2B3A55" />
                  <XAxis dataKey="frame" tick={{ fill:'#7A90B4',fontSize:9 }} />
                  <YAxis tick={{ fill:'#7A90B4',fontSize:9 }} />
                  <Tooltip contentStyle={{ background:'#1C2438',border:'1px solid #2B3A55',borderRadius:8,fontSize:11 }} />
                  <Line dataKey="proElbow" stroke="#34D87E" strokeWidth={2} dot={false} name="Pro Elbow" />
                  <Line dataKey="stuElbow" stroke="#F0614A" strokeWidth={2} dot={false} name="Stu Elbow" strokeDasharray="4 2" />
                  <Line dataKey="proKnee" stroke="#5EADF5" strokeWidth={1.5} dot={false} name="Pro Knee" />
                  <Line dataKey="stuKnee" stroke="#F5C842" strokeWidth={1.5} dot={false} name="Stu Knee" strokeDasharray="4 2" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Recommendations */}
          <div className="card p-5">
            <h3 className="font-heading font-semibold text-sm text-fg mb-4">Recommendations</h3>
            <div className="flex gap-1 mb-4">
              {(['adopt','good','skip'] as const).map(t => (
                <button key={t} onClick={() => setActiveTab(t)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${activeTab === t ? 'bg-sky/10 text-sky border border-sky/20' : 'text-muted hover:bg-surface2'}`}>
                  {t === 'adopt' ? '✅ Adopt' : t === 'good' ? '👍 Keep' : '⛔ Skip'}
                  <span className="ml-1 text-muted">({res.recommendations.filter(r => r.type === t).length})</span>
                </button>
              ))}
            </div>
            <div className="space-y-2">
              {res.recommendations.filter(r => r.type === activeTab).map((r, i) => (
                <motion.div key={i} initial={{ opacity: 0, x: -10 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: i * 0.05 }}
                  className="p-4 rounded-lg bg-surface2 border border-border">
                  <div className="flex items-start justify-between gap-3">
                    <div className="flex-1">
                      <p className="font-medium text-fg text-sm">{r.headline}</p>
                      <p className="text-muted text-xs mt-1">{r.detail}</p>
                      {r.drill && <p className="text-sky text-xs mt-2 font-medium">Drill: {r.drill}</p>}
                    </div>
                    <span className="font-heading font-bold text-sm" style={{ color: scoreColor(r.score) }}>{r.score}%</span>
                  </div>
                </motion.div>
              ))}
            </div>
          </div>

          <button className="btn-secondary w-full justify-center">
            <Download size={14} /> Export PDF Report
          </button>
        </motion.div>
      )}
      </AnimatePresence>
    </div>
  );
}
