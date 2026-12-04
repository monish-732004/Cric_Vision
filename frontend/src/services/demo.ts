/**
 * Demo data adapters — clearly labelled as simulated/demo.
 * Replace with real API calls when FastAPI backend is available.
 * API base: import.meta.env.VITE_API_URL (default: http://localhost:8000)
 */
import type {
  KPI, AnalysisSession, ModelBenchmark, ShotDistribution,
  DeliveryStats, StudentProgress, CoachingResult,
} from '../types';

export const IS_DEMO = true;

export const dashboardKPIs: KPI[] = [
  { label: 'Balls Analysed',       value: '24,831',  delta: '+1,204 this week', trend: 'up'      },
  { label: 'Shot Recognition',     value: '89.2%',   delta: '+1.4%',            trend: 'up', unit: 'acc' },
  { label: 'Model F1 Score',       value: '0.872',   delta: '+0.021',           trend: 'up'      },
  { label: 'Active Coaching',      value: '7',       delta: '3 new today',      trend: 'neutral' },
];

export const recentSessions: AnalysisSession[] = [
  { id: 'S001', player: 'Virat Kohli',    type: 'batting',  date: '2026-10-13', status: 'complete',   score: 91, shotClass: 'Cover Drive' },
  { id: 'S002', player: 'Rohit Sharma',   type: 'batting',  date: '2026-10-12', status: 'complete',   score: 84, shotClass: 'Pull Shot'   },
  { id: 'S003', player: 'Jasprit Bumrah', type: 'bowling',  date: '2026-10-12', status: 'complete',   score: 94 },
  { id: 'S004', player: 'Shubman Gill',   type: 'coaching', date: '2026-10-11', status: 'processing' },
  { id: 'S005', player: 'Yashasvi J.',    type: 'batting',  date: '2026-10-11', status: 'complete',   score: 78, shotClass: 'Flick'       },
  { id: 'S006', player: 'Mohammed S.',    type: 'bowling',  date: '2026-10-10', status: 'pending'    },
];

export const shotDistribution: ShotDistribution[] = [
  { name: 'Cover Drive',    count: 312, pct: 18 },
  { name: 'Pull',           count: 268, pct: 16 },
  { name: 'Flick',          count: 231, pct: 14 },
  { name: 'Square Cut',     count: 198, pct: 12 },
  { name: 'Sweep',          count: 187, pct: 11 },
  { name: 'Straight Drive', count: 156, pct: 9  },
  { name: 'Defensive',      count: 143, pct: 8  },
  { name: 'Other',          count: 205, pct: 12 },
];

export const performanceTrend = Array.from({ length: 12 }, (_, i) => ({
  month: ['Nov','Dec','Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct'][i],
  accuracy: 78 + Math.round(Math.random() * 12),
  f1: 0.76 + Math.random() * 0.12,
  sessions: 40 + Math.round(Math.random() * 60),
}));

export const modelBenchmarks: ModelBenchmark[] = [
  { name: 'CricNet (Proposed)',       accuracy: 89.2, f1: 0.872, latencyMs: 24,  params: '28M',  flops: '4.2G',  isProposed: true,    task: 'Shot Classification', dataset: 'CricShot10k', architecture: 'EfficientNetV2-S + Temporal Attention + GRU' },
  { name: 'MobileNetV2 + BiLSTM',     accuracy: 86.4, f1: 0.841, latencyMs: 18,  params: '8.2M', flops: '1.8G',  isProduction: true,  task: 'Shot Classification', dataset: 'CricShot10k', architecture: 'MobileNetV2 backbone + Bidirectional LSTM (128 units)' },
  { name: 'ResNet50 + LSTM',          accuracy: 84.1, f1: 0.822, latencyMs: 38,  params: '25M',  flops: '8.2G',  task: 'Shot Classification', dataset: 'CricShot10k', architecture: 'ResNet50 + LSTM (256 units)' },
  { name: 'TimeSformer',              accuracy: 87.9, f1: 0.856, latencyMs: 112, params: '121M', flops: '196G',  task: 'Shot Classification', dataset: 'CricShot10k', architecture: 'Divided Space-Time Attention' },
  { name: 'I3D',                      accuracy: 85.6, f1: 0.838, latencyMs: 67,  params: '12M',  flops: '108G',  task: 'Shot Classification', dataset: 'CricShot10k', architecture: 'Inflated 3D ConvNets (RGB stream)' },
  { name: 'ST-GCN',                   accuracy: 82.3, f1: 0.801, latencyMs: 29,  params: '3.1M', flops: '0.8G',  task: 'Action Recognition',  dataset: 'JUCricket',   architecture: 'Spatial-Temporal Graph Convolutional Network' },
];

export const deliveryStats: DeliveryStats[] = [
  { type: 'Outswing',    count: 142, economy: 5.2, wickets: 18 },
  { type: 'Inswing',     count: 98,  economy: 4.8, wickets: 14 },
  { type: 'Off Spin',    count: 211, economy: 6.1, wickets: 22 },
  { type: 'Leg Spin',    count: 187, economy: 6.4, wickets: 28 },
  { type: 'Yorker',      count: 64,  economy: 3.9, wickets: 12 },
  { type: 'Bouncer',     count: 89,  economy: 5.8, wickets: 9  },
  { type: 'Slower Ball', count: 76,  economy: 5.1, wickets: 11 },
];

export const students: StudentProgress[] = [
  { id: 'P1', name: 'Arjun Mehta',   sessions: 12, lastSeen: '2026-10-13', overallScore: 74,
    skills: { 'Cover Drive': 82, 'Pull Shot': 68, 'Footwork': 71, 'Timing': 79, 'Defense': 65 },
    trend: [58,62,65,67,70,68,72,74] },
  { id: 'P2', name: 'Priya Sharma',  sessions: 8,  lastSeen: '2026-10-11', overallScore: 61,
    skills: { 'Cover Drive': 70, 'Pull Shot': 55, 'Footwork': 60, 'Timing': 63, 'Defense': 58 },
    trend: [45,49,52,54,57,60,61,61] },
  { id: 'P3', name: 'Ravi Khanna',   sessions: 21, lastSeen: '2026-10-12', overallScore: 88,
    skills: { 'Cover Drive': 91, 'Pull Shot': 85, 'Footwork': 88, 'Timing': 92, 'Defense': 84 },
    trend: [72,75,77,80,82,83,86,88] },
];

export const demoCoachingResult: CoachingResult = {
  overallScore: 78,
  verdict: 'Good technique with fixable timing issues',
  dtwDistance: 12.4,
  alignmentRatio: 0.83,
  phaseScores: [
    { phase: 'Setup / Guard',          score: 85 },
    { phase: 'Backlift',               score: 72 },
    { phase: 'Downswing + Contact',    score: 68 },
    { phase: 'Follow-Through',         score: 81 },
  ],
  jointAngles: [
    { name: 'Elbow', pro: Array.from({length:30},(_,i)=>120+15*Math.sin(i/4)), student: Array.from({length:30},(_,i)=>115+12*Math.sin(i/4+0.3)) },
    { name: 'Knee',  pro: Array.from({length:30},(_,i)=>145+10*Math.sin(i/3)), student: Array.from({length:30},(_,i)=>138+9*Math.sin(i/3+0.2))  },
    { name: 'Trunk Lean', pro: Array.from({length:30},(_,i)=>12+5*Math.cos(i/5)), student: Array.from({length:30},(_,i)=>16+6*Math.cos(i/5+0.4)) },
    { name: 'Shoulder', pro: Array.from({length:30},(_,i)=>90+20*Math.sin(i/4)), student: Array.from({length:30},(_,i)=>85+18*Math.sin(i/4+0.5)) },
  ],
  recommendations: [
    { type: 'adopt', headline: 'Earlier bat lift', detail: 'Pro initiates backlift 0.3s earlier. Drill: shadow batting with a metronome.', drill: 'Metronome backlift drill — 3 sets × 20 reps', score: 68 },
    { type: 'adopt', headline: 'Deeper knee bend at contact', detail: 'Student knee angle at contact is ~7° shallower than pro.', drill: 'Front-foot drive against a tee — focus on knee over toe', score: 72 },
    { type: 'good',  headline: 'Head position excellent', detail: 'Head remains still and level through the stroke — matches pro.', score: 92 },
    { type: 'good',  headline: 'Follow-through timing solid', detail: 'Extension through the line of the ball is well executed.', score: 84 },
    { type: 'skip',  headline: 'Avoid over-rotation of hips', detail: 'Current hip rotation is acceptable; over-correction may reduce power.', score: 78 },
  ],
  bodyPartScores: {
    Head:     { pro: 8.9, student: 8.4, grade: 'A' },
    Shoulder: { pro: 8.2, student: 7.1, grade: 'B' },
    Hand:     { pro: 7.8, student: 6.4, grade: 'C' },
    Hip:      { pro: 8.5, student: 7.8, grade: 'B' },
    Feet:     { pro: 8.1, student: 7.2, grade: 'B' },
  },
};
