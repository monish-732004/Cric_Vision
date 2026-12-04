import { useState, useRef, useCallback, useEffect } from 'react';
import { motion } from 'framer-motion';
import { Upload, Play, Pause, ChevronLeft, ChevronRight, AlertTriangle } from 'lucide-react';
import {
  ResponsiveContainer, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, BarChart, Bar
} from 'recharts';
import DemoNotice from '../components/common/DemoNotice';
import { shotDistribution } from '../services/demo';

const DEMO_ANGLES = Array.from({ length: 60 }, (_, i) => ({
  frame: i,
  elbow: 120 + 20 * Math.sin(i / 8),
  knee:  145 + 12 * Math.sin(i / 6 + 0.5),
  shoulder: 90 + 18 * Math.cos(i / 7),
}));

const SHOT_CLASSES = ['Cover Drive','Pull Shot','Flick','Square Cut','Sweep','Straight Drive','Defensive','Reverse Sweep'];

interface SkeletonPoint { x: number; y: number; }

const DEMO_SKELETON: SkeletonPoint[] = [
  {x:0.5,y:0.08},{x:0.5,y:0.16},{x:0.42,y:0.16},{x:0.38,y:0.24},{x:0.34,y:0.3},
  {x:0.58,y:0.16},{x:0.62,y:0.24},{x:0.66,y:0.3},{x:0.46,y:0.32},{x:0.54,y:0.32},
  {x:0.44,y:0.46},{x:0.56,y:0.46},{x:0.42,y:0.62},{x:0.58,y:0.62},{x:0.40,y:0.78},{x:0.60,y:0.78},
];

const SKELETON_EDGES = [[0,1],[1,2],[2,3],[3,4],[1,5],[5,6],[6,7],[1,8],[1,9],[8,10],[9,11],[10,12],[11,13],[12,14],[13,15]];

export default function ShotAnalysis() {
  const [file, setFile] = useState<File | null>(null);
  const [videoUrl, setVideoUrl] = useState<string>('');
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [showSkeleton, setShowSkeleton] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [analysed, setAnalysed] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const videoRef = useRef<HTMLVideoElement>(null!);
  const canvasRef = useRef<HTMLCanvasElement>(null!);
  const dropRef = useRef<HTMLDivElement>(null!);

  const detectedShot = SHOT_CLASSES[2];
  const confidence = 0.847;

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    const f = e.dataTransfer.files[0];
    if (!f) return;
    if (!['video/mp4','video/quicktime','video/avi','video/x-matroska'].includes(f.type)) {
      setError('Unsupported file type. Please upload MP4, MOV, AVI, or MKV.'); return;
    }
    setError(''); setFile(f); setVideoUrl(URL.createObjectURL(f));
  }, []);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setError(''); setFile(f); setVideoUrl(URL.createObjectURL(f));
  };

  const runAnalysis = async () => {
    if (!file) return;
    setLoading(true);
    await new Promise(r => setTimeout(r, 1800)); // simulate API call
    setAnalysed(true); setLoading(false);
  };

  useEffect(() => {
    if (!videoRef.current || !canvasRef.current || !showSkeleton) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d')!;
    const video = videoRef.current;
    canvas.width = video.clientWidth;
    canvas.height = video.clientHeight;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!analysed && !file) return; // no demo overlay unless video loaded

    const pts = DEMO_SKELETON.map(p => ({ x: p.x * canvas.width, y: p.y * canvas.height }));
    ctx.strokeStyle = '#34D87E'; ctx.lineWidth = 2;
    SKELETON_EDGES.forEach(([a, b]) => {
      ctx.beginPath(); ctx.moveTo(pts[a].x, pts[a].y); ctx.lineTo(pts[b].x, pts[b].y); ctx.stroke();
    });
    ctx.fillStyle = '#34D87E';
    pts.forEach(p => { ctx.beginPath(); ctx.arc(p.x, p.y, 4, 0, Math.PI * 2); ctx.fill(); });
  }, [frame, showSkeleton, analysed, file]);

  const togglePlay = () => {
    if (!videoRef.current) return;
    if (playing) videoRef.current.pause(); else videoRef.current.play();
    setPlaying(!playing);
  };

  return (
    <div className="flex-1 overflow-y-auto p-6 space-y-5">
      <DemoNotice message="No real API connected. Upload a video for skeleton overlay preview. Shot classification shows demo results." />

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-5">
        {/* Upload + Video */}
        <div className="xl:col-span-2 space-y-4">
          {!videoUrl ? (
            <div
              ref={dropRef}
              onDrop={handleDrop}
              onDragOver={e => e.preventDefault()}
              className="card border-dashed border-2 p-12 flex flex-col items-center gap-4 cursor-pointer hover:border-pitch/50 transition-colors"
              onClick={() => document.getElementById('file-input')?.click()}
            >
              <div className="w-16 h-16 rounded-full bg-pitch/10 border border-pitch/20 flex items-center justify-center">
                <Upload size={24} className="text-pitch" />
              </div>
              <div className="text-center">
                <p className="font-heading font-semibold text-fg">Drop your batting video here</p>
                <p className="text-xs text-muted mt-1">MP4, MOV, AVI, MKV — up to 500MB</p>
              </div>
              {error && <p className="text-ball text-xs flex items-center gap-1"><AlertTriangle size={11} />{error}</p>}
              <input id="file-input" type="file" accept="video/*" className="hidden" onChange={handleFileChange} />
            </div>
          ) : (
            <div className="card overflow-hidden">
              <div className="relative bg-black">
                <video
                  ref={videoRef}
                  src={videoUrl}
                  className="w-full max-h-[360px] object-contain"
                  onTimeUpdate={() => setFrame(Math.floor((videoRef.current?.currentTime ?? 0) * 30))}
                  playsInline
                />
                {showSkeleton && (
                  <canvas ref={canvasRef} className="absolute inset-0 pointer-events-none" />
                )}
                {!analysed && (
                  <div className="absolute top-2 left-2 badge border-gold/30 text-gold bg-gold/10 text-xs">
                    DEMO OVERLAY
                  </div>
                )}
              </div>

              {/* Controls */}
              <div className="p-3 flex items-center gap-3 border-t border-border">
                <button onClick={togglePlay} className="w-8 h-8 rounded-full bg-pitch text-bg flex items-center justify-center">
                  {playing ? <Pause size={14} /> : <Play size={14} />}
                </button>
                <input
                  type="range" min={0} max={300} value={frame}
                  onChange={e => { setFrame(+e.target.value); if (videoRef.current) videoRef.current.currentTime = +e.target.value / 30; }}
                  className="flex-1 accent-pitch h-1"
                />
                <button onClick={() => setFrame(f => Math.max(0, f - 1))} className="text-muted hover:text-fg"><ChevronLeft size={14} /></button>
                <button onClick={() => setFrame(f => f + 1)} className="text-muted hover:text-fg"><ChevronRight size={14} /></button>
                <select value={speed} onChange={e => { setSpeed(+e.target.value); if(videoRef.current) videoRef.current.playbackRate = +e.target.value; }}
                  className="text-xs bg-surface2 border border-border rounded px-2 py-1 text-fg">
                  {[0.25, 0.5, 1, 1.5, 2].map(s => <option key={s} value={s}>{s}x</option>)}
                </select>
                <button onClick={() => setShowSkeleton(!showSkeleton)}
                  className={`text-xs px-2 py-1 rounded border transition-colors ${showSkeleton ? 'border-pitch/30 text-pitch' : 'border-border text-muted'}`}>
                  Skeleton
                </button>
                <span className="text-xs text-muted">F {frame}</span>
              </div>
            </div>
          )}

          {/* Analyse button */}
          {file && !analysed && (
            <button onClick={runAnalysis} disabled={loading} className="btn-primary w-full justify-center">
              {loading ? <span className="animate-spin">⏳</span> : <Play size={14} />}
              {loading ? 'Analysing…' : 'Run Shot Analysis'}
            </button>
          )}

          {/* Joint angles */}
          {(analysed || file) && (
            <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="card p-5">
              <h3 className="font-heading font-semibold text-sm text-fg mb-3">Joint Angle Curves</h3>
              {!analysed && <DemoNotice message="Run analysis to get real joint angles. Showing demo curves." />}
              <ResponsiveContainer width="100%" height={200}>
                <LineChart data={DEMO_ANGLES}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#2B3A55" />
                  <XAxis dataKey="frame" tick={{ fill: '#7A90B4', fontSize: 10 }} label={{ value: 'Frame', fill: '#7A90B4', fontSize: 10, position: 'insideBottom', offset: -2 }} />
                  <YAxis tick={{ fill: '#7A90B4', fontSize: 10 }} />
                  <Tooltip contentStyle={{ background: '#1C2438', border: '1px solid #2B3A55', borderRadius: 8, fontSize: 11 }} />
                  <Line dataKey="elbow"    stroke="#34D87E" strokeWidth={2} dot={false} name="Elbow" />
                  <Line dataKey="knee"     stroke="#5EADF5" strokeWidth={2} dot={false} name="Knee" />
                  <Line dataKey="shoulder" stroke="#F5C842" strokeWidth={1.5} dot={false} name="Shoulder" strokeDasharray="4 2" />
                </LineChart>
              </ResponsiveContainer>
            </motion.div>
          )}
        </div>

        {/* Side panel */}
        <div className="space-y-4">
          {/* Shot result */}
          <div className="card p-5">
            <p className="section-label mb-3">Detected Shot</p>
            {analysed ? (
              <>
                <div className="font-heading font-bold text-2xl text-pitch mb-1">{detectedShot}</div>
                <div className="flex items-center gap-2 mb-4">
                  <div className="flex-1 h-2 bg-surface2 rounded-full overflow-hidden">
                    <div className="h-full bg-pitch rounded-full" style={{ width: `${confidence * 100}%` }} />
                  </div>
                  <span className="text-xs text-pitch font-semibold">{(confidence * 100).toFixed(1)}%</span>
                </div>
                <div className="space-y-1.5">
                  {SHOT_CLASSES.slice(0, 5).map((s, i) => (
                    <div key={s} className="flex items-center gap-2 text-xs">
                      <div className="flex-1 h-1 bg-surface2 rounded-full overflow-hidden">
                        <div className="h-full rounded-full" style={{
                          width: `${i === 2 ? 84.7 : Math.max(5, 70 - i * 15)}%`,
                          background: i === 2 ? '#34D87E' : '#2B3A55'
                        }} />
                      </div>
                      <span className={`w-20 text-right ${i === 2 ? 'text-pitch font-medium' : 'text-muted'}`}>{s}</span>
                    </div>
                  ))}
                </div>
              </>
            ) : (
              <p className="text-muted text-sm">Upload a video and run analysis.</p>
            )}
          </div>

          {/* KPIs */}
          {analysed && (
            <div className="card p-5 space-y-3">
              <p className="section-label">Performance KPIs</p>
              {[
                ['Bat Speed',      '94 km/h',  'pitch'],
                ['Contact Point',  'Front foot', 'sky'],
                ['Head Position',  'Still',    'pitch'],
                ['Follow-through', 'Complete', 'gold'],
              ].map(([k, v, c]) => (
                <div key={k as string} className="flex items-center justify-between text-sm">
                  <span className="text-muted">{k}</span>
                  <span className={`font-medium text-${c as string}`}>{v}</span>
                </div>
              ))}
            </div>
          )}

          {/* Shot distribution chart */}
          <div className="card p-5">
            <p className="section-label mb-3">Session Distribution</p>
            <ResponsiveContainer width="100%" height={160}>
              <BarChart data={shotDistribution.slice(0,6)} layout="vertical" margin={{ left: 10 }}>
                <XAxis type="number" tick={{ fill: '#7A90B4', fontSize: 10 }} />
                <YAxis type="category" dataKey="name" tick={{ fill: '#7A90B4', fontSize: 10 }} width={80} />
                <Tooltip contentStyle={{ background: '#1C2438', border: '1px solid #2B3A55', borderRadius: 8, fontSize: 11 }} />
                <Bar dataKey="count" fill="#34D87E" radius={[0,4,4,0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
