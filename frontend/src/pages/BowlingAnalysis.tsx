import { useState } from 'react';
import { motion } from 'framer-motion';
import { Upload, Play, AlertTriangle } from 'lucide-react';
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis, ScatterChart, Scatter, ZAxis
} from 'recharts';
import DemoNotice from '../components/common/DemoNotice';
import { deliveryStats } from '../services/demo';

const DELIVERY_TYPES = ['Outswing','Inswing','Off Spin','Leg Spin','Yorker','Bouncer','Slower Ball','Seam Straight'];

const radarData = [
  { metric: 'Line',    score: 82 }, { metric: 'Length',  score: 75 },
  { metric: 'Pace',    score: 91 }, { metric: 'Swing',   score: 68 },
  { metric: 'Seam',   score: 74 }, { metric: 'Variety', score: 65 },
];

const pitchMap = Array.from({ length: 40 }, () => ({
  x: 1.5 + Math.random() * 5, y: 2 + Math.random() * 14, z: Math.random() * 30 + 10
}));

export default function BowlingAnalysis() {
  const [file, setFile] = useState<File | null>(null);
  const [videoUrl, setVideoUrl] = useState('');
  const [analysed, setAnalysed] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleFile = (f: File) => {
    if (!f.type.startsWith('video/')) { setError('Please upload a video file.'); return; }
    setError(''); setFile(f); setVideoUrl(URL.createObjectURL(f));
  };

  const runAnalysis = async () => {
    setLoading(true);
    await new Promise(r => setTimeout(r, 1600));
    setAnalysed(true); setLoading(false);
  };

  return (
    <div className="flex-1 overflow-y-auto p-6 space-y-5">
      <DemoNotice message="Bowl Release Challenge dataset active. Delivery classification uses demo results until API is connected." />

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-5">
        {/* Upload + video */}
        <div className="xl:col-span-2 space-y-4">
          {!videoUrl ? (
            <div
              onDrop={e => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) handleFile(f); }}
              onDragOver={e => e.preventDefault()}
              className="card border-dashed border-2 p-12 flex flex-col items-center gap-4 cursor-pointer hover:border-ball/50 transition-colors"
              onClick={() => document.getElementById('bowl-input')?.click()}
            >
              <div className="w-16 h-16 rounded-full bg-ball/10 border border-ball/20 flex items-center justify-center">
                <Upload size={24} className="text-ball" />
              </div>
              <div className="text-center">
                <p className="font-heading font-semibold text-fg">Drop bowling footage here</p>
                <p className="text-xs text-muted mt-1">MP4, MOV, AVI · Full delivery or highlights clip</p>
              </div>
              {error && <p className="text-ball text-xs flex items-center gap-1"><AlertTriangle size={11} />{error}</p>}
              <input id="bowl-input" type="file" accept="video/*" className="hidden" onChange={e => { const f = e.target.files?.[0]; if (f) handleFile(f); }} />
            </div>
          ) : (
            <div className="card overflow-hidden">
              <video src={videoUrl} controls className="w-full max-h-[320px] bg-black object-contain" playsInline />
            </div>
          )}

          {file && !analysed && (
            <button onClick={runAnalysis} disabled={loading} className="btn-primary w-full justify-center" style={{ background: '#F0614A', color: '#fff' }}>
              {loading ? <span className="animate-spin">⏳</span> : <Play size={14} />}
              {loading ? 'Analysing Delivery…' : 'Classify Delivery'}
            </button>
          )}

          {/* Delivery stats table */}
          <div className="card p-5">
            <h3 className="font-heading font-semibold text-sm text-fg mb-4">Delivery Breakdown</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead><tr className="border-b border-border">
                  {['Type','Count','Economy','Wickets'].map(h => (
                    <th key={h} className="text-left py-2 px-3 text-xs text-muted">{h}</th>
                  ))}
                </tr></thead>
                <tbody>
                  {deliveryStats.map(d => (
                    <tr key={d.type} className="border-b border-border/40 hover:bg-surface2">
                      <td className="py-2.5 px-3 font-medium text-fg">{d.type}</td>
                      <td className="py-2.5 px-3 text-muted">{d.count}</td>
                      <td className="py-2.5 px-3">
                        <span className={d.economy < 5 ? 'text-pitch' : d.economy > 6.2 ? 'text-ball' : 'text-gold'}>
                          {d.economy.toFixed(1)}
                        </span>
                      </td>
                      <td className="py-2.5 px-3 text-fg">{d.wickets}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        {/* Side panel */}
        <div className="space-y-4">
          {/* Detected delivery */}
          <div className="card p-5">
            <p className="section-label mb-3">Detected Delivery</p>
            {analysed ? (
              <>
                <div className="font-heading font-bold text-2xl text-ball mb-1">Outswing</div>
                <div className="flex items-center gap-2 mb-4">
                  <div className="flex-1 h-2 bg-surface2 rounded-full overflow-hidden">
                    <div className="h-full bg-ball rounded-full" style={{ width: '87.3%' }} />
                  </div>
                  <span className="text-xs text-ball font-semibold">87.3%</span>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  {[['Speed','142 km/h'],['Line','Off stump'],['Length','Good length'],['Swing','6.2°']].map(([k,v]) => (
                    <div key={k} className="bg-surface2 rounded-lg p-2 text-xs">
                      <div className="text-muted">{k}</div>
                      <div className="font-medium text-fg mt-0.5">{v}</div>
                    </div>
                  ))}
                </div>
              </>
            ) : (
              <p className="text-muted text-sm">Upload a delivery clip to classify.</p>
            )}
          </div>

          {/* Radar */}
          <div className="card p-5">
            <p className="section-label mb-3">Bowling Attributes</p>
            <ResponsiveContainer width="100%" height={200}>
              <RadarChart data={radarData}>
                <PolarGrid stroke="#2B3A55" />
                <PolarAngleAxis dataKey="metric" tick={{ fill: '#7A90B4', fontSize: 10 }} />
                <PolarRadiusAxis domain={[0,100]} tick={false} />
                <Radar dataKey="score" stroke="#F0614A" fill="#F0614A" fillOpacity={0.2} />
              </RadarChart>
            </ResponsiveContainer>
          </div>

          {/* Economy chart */}
          <div className="card p-5">
            <p className="section-label mb-3">Economy by Type</p>
            <ResponsiveContainer width="100%" height={160}>
              <BarChart data={deliveryStats} margin={{ left: -20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#2B3A55" />
                <XAxis dataKey="type" tick={{ fill: '#7A90B4', fontSize: 8 }} interval={0} angle={-30} textAnchor="end" height={50} />
                <YAxis tick={{ fill: '#7A90B4', fontSize: 10 }} domain={[0,8]} />
                <Tooltip contentStyle={{ background:'#1C2438',border:'1px solid #2B3A55',borderRadius:8,fontSize:11 }} />
                <Bar dataKey="economy" fill="#5EADF5" radius={[4,4,0,0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
