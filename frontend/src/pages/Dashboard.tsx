import { motion } from 'framer-motion';
import { useNavigate } from 'react-router-dom';
import { ArrowRight, Video, Zap, Users, ChevronRight } from 'lucide-react';
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip,
  LineChart, Line, CartesianGrid, Cell
} from 'recharts';
import CricketBallScene from '../components/three/CricketBallScene';
import KpiCard from '../components/common/KpiCard';
import StatusBadge from '../components/common/StatusBadge';
import DemoNotice from '../components/common/DemoNotice';
import {
  dashboardKPIs, recentSessions, shotDistribution,
  performanceTrend, modelBenchmarks, IS_DEMO
} from '../services/demo';

const QUICK_ACTIONS = [
  { label: 'Shot Analysis',    desc: 'Upload batting video',      icon: Video,    to: '/shot-analysis',       color: 'pitch' },
  { label: 'Bowling Analysis', desc: 'Classify deliveries',       icon: Zap,      to: '/bowling-analysis',    color: 'ball'  },
  { label: 'Coaching Studio',  desc: 'Compare pro vs student',    icon: Users,    to: '/coaching-studio',     color: 'sky'   },
];

const COLOR_MAP: Record<string, string> = { pitch:'#34D87E', ball:'#F0614A', sky:'#5EADF5', gold:'#F5C842' };

const fadeUp = { initial:{opacity:0,y:20}, animate:{opacity:1,y:0} };

export default function Dashboard() {
  const navigate = useNavigate();

  return (
    <div className="flex-1 overflow-y-auto p-6 space-y-6">
      {IS_DEMO && <DemoNotice />}

      {/* Hero */}
      <motion.div
        {...fadeUp} transition={{ duration: 0.4 }}
        className="relative rounded-xl overflow-hidden border border-border bg-surface min-h-[320px] flex"
      >
        {/* Text side */}
        <div className="flex-1 p-8 flex flex-col justify-center gap-5 z-10">
          <div>
            <p className="section-label mb-2">AI-Powered Cricket Intelligence</p>
            <h2 className="font-heading font-bold text-4xl md:text-5xl text-fg leading-tight">
              See the Game.<br />
              <span className="text-gradient-pitch">Decode the Motion.</span>
            </h2>
          </div>
          <p className="text-muted text-sm max-w-sm leading-relaxed">
            Real-time biomechanics analysis, shot recognition, and coaching intelligence powered
            by JUCricket, CricShot10k, and Bowl Release Challenge datasets.
          </p>
          <div className="flex items-center gap-3 flex-wrap">
            <button className="btn-primary" onClick={() => navigate('/shot-analysis')}>
              <Video size={14} /> Analyse a Session
            </button>
            <button className="btn-secondary" onClick={() => navigate('/algorithm-comparison')}>
              Explore Analytics <ArrowRight size={14} />
            </button>
          </div>
        </div>

        {/* 3D Ball */}
        <div className="hidden md:block absolute right-0 top-0 w-[380px] h-full pointer-events-none">
          <CricketBallScene />
        </div>

        {/* Gradient fade */}
        <div className="absolute inset-y-0 right-64 w-48 bg-gradient-to-r from-surface to-transparent pointer-events-none hidden md:block" />
      </motion.div>

      {/* KPIs */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        {dashboardKPIs.map((kpi, i) => (
          <KpiCard key={kpi.label} {...kpi} delay={i * 0.07} />
        ))}
      </div>

      {/* Charts row */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Shot distribution */}
        <motion.div {...fadeUp} transition={{ duration: 0.4, delay: 0.15 }} className="card p-5">
          <h3 className="font-heading font-semibold text-base text-fg mb-4">Shot Distribution</h3>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={shotDistribution} margin={{ top: 0, right: 0, bottom: 0, left: -20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#2B3A55" />
              <XAxis dataKey="name" tick={{ fill: '#7A90B4', fontSize: 10 }} interval={0} angle={-35} textAnchor="end" height={60} />
              <YAxis tick={{ fill: '#7A90B4', fontSize: 10 }} />
              <Tooltip contentStyle={{ background: '#1C2438', border: '1px solid #2B3A55', borderRadius: 8, fontSize: 12 }} />
              <Bar dataKey="count" radius={[4,4,0,0]}>
                {shotDistribution.map((_, i) => (
                  <Cell key={i} fill={`hsl(${148 + i * 20},65%,${45 + i * 2}%)`} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </motion.div>

        {/* Performance trend */}
        <motion.div {...fadeUp} transition={{ duration: 0.4, delay: 0.2 }} className="card p-5">
          <h3 className="font-heading font-semibold text-base text-fg mb-4">Model Accuracy Trend</h3>
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={performanceTrend} margin={{ top: 0, right: 0, bottom: 0, left: -20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#2B3A55" />
              <XAxis dataKey="month" tick={{ fill: '#7A90B4', fontSize: 11 }} />
              <YAxis tick={{ fill: '#7A90B4', fontSize: 11 }} domain={[70,100]} />
              <Tooltip contentStyle={{ background: '#1C2438', border: '1px solid #2B3A55', borderRadius: 8, fontSize: 12 }} />
              <Line type="monotone" dataKey="accuracy" stroke="#34D87E" strokeWidth={2} dot={false} />
              <Line type="monotone" dataKey="sessions" stroke="#5EADF5" strokeWidth={1.5} strokeDasharray="4 2" dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </motion.div>
      </div>

      {/* Recent sessions + quick actions */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
        {/* Sessions */}
        <motion.div {...fadeUp} transition={{ duration: 0.4, delay: 0.25 }} className="card xl:col-span-2 p-5">
          <div className="flex items-center justify-between mb-4">
            <h3 className="font-heading font-semibold text-base text-fg">Recent Sessions</h3>
            <button onClick={() => navigate('/progression-tracker')} className="text-xs text-muted hover:text-pitch flex items-center gap-1 transition-colors">
              View all <ChevronRight size={11} />
            </button>
          </div>
          <div className="space-y-2">
            {recentSessions.map((s) => (
              <div key={s.id} className="flex items-center gap-4 p-3 rounded-lg bg-surface2 hover:bg-border/30 transition-colors cursor-pointer group">
                <div className="w-9 h-9 rounded-lg bg-surface flex items-center justify-center border border-border flex-shrink-0">
                  {s.type === 'batting' ? <Video size={14} className="text-pitch" /> :
                   s.type === 'bowling' ? <Zap size={14} className="text-ball" /> :
                   <Users size={14} className="text-sky" />}
                </div>
                <div className="flex-1 min-w-0">
                  <p className="text-sm font-medium text-fg truncate">{s.player}</p>
                  <p className="text-xs text-muted">{s.date} · {s.shotClass ?? s.type}</p>
                </div>
                {s.score != null && (
                  <span className="text-sm font-bold font-heading text-pitch">{s.score}%</span>
                )}
                <StatusBadge status={s.status} />
              </div>
            ))}
          </div>
        </motion.div>

        {/* Quick actions */}
        <motion.div {...fadeUp} transition={{ duration: 0.4, delay: 0.3 }} className="card p-5">
          <h3 className="font-heading font-semibold text-base text-fg mb-4">Quick Actions</h3>
          <div className="grid grid-cols-2 xl:grid-cols-1 gap-2">
            {QUICK_ACTIONS.map((a) => (
              <button
                key={a.label}
                onClick={() => navigate(a.to)}
                className="flex items-center gap-3 p-3 rounded-lg bg-surface2 hover:bg-border/40 border border-transparent hover:border-border transition-all text-left group"
              >
                <div className="w-8 h-8 rounded-lg flex items-center justify-center flex-shrink-0"
                     style={{ background: `${COLOR_MAP[a.color]}15`, border: `1px solid ${COLOR_MAP[a.color]}30` }}>
                  <a.icon size={14} style={{ color: COLOR_MAP[a.color] }} />
                </div>
                <div className="hidden xl:block min-w-0">
                  <p className="text-sm font-medium text-fg">{a.label}</p>
                  <p className="text-xs text-muted">{a.desc}</p>
                </div>
                <span className="xl:hidden text-xs text-fg font-medium">{a.label}</span>
              </button>
            ))}
          </div>
        </motion.div>
      </div>

      {/* Model benchmark preview */}
      <motion.div {...fadeUp} transition={{ duration: 0.4, delay: 0.35 }} className="card p-5">
        <div className="flex items-center justify-between mb-4">
          <h3 className="font-heading font-semibold text-base text-fg">Model Performance</h3>
          <button onClick={() => navigate('/algorithm-comparison')} className="text-xs text-muted hover:text-pitch flex items-center gap-1 transition-colors">
            Full comparison <ChevronRight size={11} />
          </button>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-border">
                {['Model','Accuracy','F1','Latency','Params'].map(h => (
                  <th key={h} className="text-left py-2 px-3 text-xs text-muted font-medium">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {modelBenchmarks.slice(0,4).map((m) => (
                <tr key={m.name} className="border-b border-border/50 hover:bg-surface2 transition-colors">
                  <td className="py-2.5 px-3">
                    <span className="font-medium text-fg">{m.name}</span>
                    {m.isProposed && <span className="ml-2 badge border-pitch/30 text-pitch bg-pitch/5">Proposed</span>}
                    {m.isProduction && <span className="ml-2 badge border-sky/30 text-sky bg-sky/5">Production</span>}
                  </td>
                  <td className="py-2.5 px-3">
                    <span className={m.accuracy >= 88 ? 'text-pitch font-semibold' : 'text-fg'}>{m.accuracy}%</span>
                  </td>
                  <td className="py-2.5 px-3 text-fg">{m.f1}</td>
                  <td className="py-2.5 px-3 text-muted">{m.latencyMs}ms</td>
                  <td className="py-2.5 px-3 text-muted">{m.params}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </motion.div>
    </div>
  );
}
