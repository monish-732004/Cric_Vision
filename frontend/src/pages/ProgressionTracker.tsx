import { useState } from 'react';
import { motion } from 'framer-motion';
import { User, TrendingUp } from 'lucide-react';
import {
  ResponsiveContainer, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis
} from 'recharts';
import DemoNotice from '../components/common/DemoNotice';
import { students } from '../services/demo';

const COLORS = ['#34D87E', '#5EADF5', '#F5C842'];

export default function ProgressionTracker() {
  const [selected, setSelected] = useState(students[0]);

  const trendData = selected.trend.map((v, i) => ({ session: i + 1, score: v }));
  const radarData = Object.entries(selected.skills).map(([skill, score]) => ({ skill, score }));
  const delta = selected.trend[selected.trend.length - 1] - selected.trend[0];
  const ratePerSession = (delta / (selected.trend.length - 1)).toFixed(1);

  return (
    <div className="flex-1 overflow-y-auto p-6 space-y-5">
      <DemoNotice message="Progression data is demo. Real student tracking requires API integration with session history." />

      <div className="grid grid-cols-1 xl:grid-cols-4 gap-5">
        {/* Student list */}
        <div className="space-y-2">
          <p className="section-label mb-3">Students</p>
          {students.map((s, i) => (
            <motion.div key={s.id} layout
              onClick={() => setSelected(s)}
              className={`card p-4 cursor-pointer transition-all ${selected.id === s.id ? 'border-pitch/30 bg-pitch/5' : 'hover:border-border/80'}`}>
              <div className="flex items-center gap-3">
                <div className="w-9 h-9 rounded-full flex items-center justify-center font-bold text-sm text-bg flex-shrink-0"
                     style={{ background: COLORS[i % COLORS.length] }}>
                  {s.name.charAt(0)}
                </div>
                <div className="flex-1 min-w-0">
                  <p className="font-medium text-fg text-sm truncate">{s.name}</p>
                  <p className="text-muted text-xs">{s.sessions} sessions</p>
                </div>
                <span className="font-heading font-bold text-sm" style={{ color: s.overallScore >= 80 ? '#34D87E' : s.overallScore >= 65 ? '#F5C842' : '#F0614A' }}>
                  {s.overallScore}%
                </span>
              </div>
              {/* Mini spark */}
              <div className="mt-2 flex items-end gap-0.5 h-6">
                {s.trend.map((v, j) => (
                  <div key={j} className="flex-1 rounded-sm" style={{ height: `${((v - 40) / 60) * 100}%`, background: COLORS[i % COLORS.length], opacity: 0.6 }} />
                ))}
              </div>
            </motion.div>
          ))}
        </div>

        {/* Main panel */}
        <div className="xl:col-span-3 space-y-4">
          {/* Header */}
          <div className="card p-5">
            <div className="flex items-center gap-4">
              <div className="w-12 h-12 rounded-full flex items-center justify-center font-bold text-lg text-bg" style={{ background: COLORS[students.indexOf(selected) % COLORS.length] }}>
                {selected.name.charAt(0)}
              </div>
              <div className="flex-1">
                <h2 className="font-heading font-bold text-xl text-fg">{selected.name}</h2>
                <p className="text-muted text-xs">Last session: {selected.lastSeen} · {selected.sessions} sessions total</p>
              </div>
              <div className="flex gap-5 text-center">
                <div><p className="font-heading font-bold text-2xl text-pitch">{selected.overallScore}%</p><p className="text-muted text-xs">Overall</p></div>
                <div><p className={`font-heading font-bold text-2xl ${delta >= 0 ? 'text-pitch' : 'text-ball'}`}>+{delta}%</p><p className="text-muted text-xs">Total gain</p></div>
                <div><p className="font-heading font-bold text-2xl text-sky">+{ratePerSession}%</p><p className="text-muted text-xs">Per session</p></div>
              </div>
            </div>
          </div>

          {/* Trend + radar */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="card p-5">
              <div className="flex items-center gap-2 mb-3">
                <TrendingUp size={13} className="text-pitch" />
                <p className="font-heading font-semibold text-sm text-fg">Score Progression</p>
              </div>
              <ResponsiveContainer width="100%" height={200}>
                <LineChart data={trendData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#2B3A55" />
                  <XAxis dataKey="session" label={{ value:'Session', fill:'#7A90B4',fontSize:10,position:'insideBottom',offset:-2 }} tick={{ fill:'#7A90B4',fontSize:10 }} />
                  <YAxis domain={[40,100]} tick={{ fill:'#7A90B4',fontSize:10 }} />
                  <Tooltip contentStyle={{ background:'#1C2438',border:'1px solid #2B3A55',borderRadius:8,fontSize:11 }} />
                  <Line dataKey="score" stroke="#34D87E" strokeWidth={2.5} dot={{ fill:'#34D87E',r:4 }} name="Overall Score" />
                </LineChart>
              </ResponsiveContainer>
            </div>

            <div className="card p-5">
              <p className="font-heading font-semibold text-sm text-fg mb-3">Skill Breakdown</p>
              <ResponsiveContainer width="100%" height={210}>
                <RadarChart data={radarData}>
                  <PolarGrid stroke="#2B3A55" />
                  <PolarAngleAxis dataKey="skill" tick={{ fill:'#7A90B4',fontSize:11 }} />
                  <PolarRadiusAxis domain={[0,100]} tick={false} />
                  <Radar dataKey="score" stroke="#5EADF5" fill="#5EADF5" fillOpacity={0.2} name={selected.name} />
                </RadarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Skill bars */}
          <div className="card p-5">
            <p className="font-heading font-semibold text-sm text-fg mb-4">Skill Scores</p>
            <div className="space-y-3">
              {Object.entries(selected.skills).map(([skill, score]) => {
                const clr = score >= 80 ? '#34D87E' : score >= 65 ? '#5EADF5' : '#F5C842';
                return (
                  <div key={skill} className="flex items-center gap-3">
                    <p className="text-sm text-fg w-32">{skill}</p>
                    <div className="flex-1 h-2 bg-surface2 rounded-full overflow-hidden">
                      <motion.div className="h-full rounded-full" style={{ background: clr }}
                        initial={{ width: 0 }} animate={{ width: `${score}%` }} transition={{ duration: 0.6, ease: 'easeOut' }} />
                    </div>
                    <span className="text-xs font-semibold w-8 text-right" style={{ color: clr }}>{score}%</span>
                  </div>
                );
              })}
            </div>
          </div>

          {/* All students comparison */}
          <div className="card p-5">
            <p className="font-heading font-semibold text-sm text-fg mb-4">Cohort Comparison</p>
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead><tr className="border-b border-border">
                  {['Student','Sessions','Overall','Cover Drive','Pull Shot','Footwork','Timing','Defense'].map(h => (
                    <th key={h} className="text-left py-2 px-3 text-xs text-muted">{h}</th>
                  ))}
                </tr></thead>
                <tbody>
                  {students.map((s, i) => (
                    <tr key={s.id} onClick={() => setSelected(s)}
                      className={`border-b border-border/40 cursor-pointer transition-colors ${selected.id === s.id ? 'bg-pitch/5' : 'hover:bg-surface2'}`}>
                      <td className="py-2.5 px-3 flex items-center gap-2">
                        <div className="w-6 h-6 rounded-full flex items-center justify-center text-xs font-bold text-bg" style={{ background: COLORS[i % COLORS.length] }}>{s.name.charAt(0)}</div>
                        <span className="font-medium text-fg">{s.name}</span>
                      </td>
                      <td className="py-2.5 px-3 text-muted">{s.sessions}</td>
                      <td className="py-2.5 px-3"><span className={`font-semibold ${s.overallScore >= 80 ? 'text-pitch' : s.overallScore >= 65 ? 'text-gold' : 'text-ball'}`}>{s.overallScore}%</span></td>
                      {Object.values(s.skills).map((v, j) => (
                        <td key={j} className="py-2.5 px-3 text-fg">{v}%</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
