export interface KPI {
  label: string;
  value: string | number;
  delta?: string;
  trend?: 'up' | 'down' | 'neutral';
  unit?: string;
}

export interface AnalysisSession {
  id: string;
  player: string;
  type: 'batting' | 'bowling' | 'coaching';
  date: string;
  status: 'complete' | 'processing' | 'pending' | 'failed';
  score?: number;
  shotClass?: string;
  thumbnail?: string;
}

export interface ModelBenchmark {
  name: string;
  accuracy: number;
  f1: number;
  latencyMs: number;
  params: string;
  flops: string;
  isProposed?: boolean;
  isProduction?: boolean;
  task: string;
  dataset: string;
  architecture: string;
}

export interface JointAngle {
  name: string;
  pro: number[];
  student: number[];
}

export interface PhaseScore {
  phase: string;
  score: number;
}

export interface Recommendation {
  headline: string;
  detail: string;
  drill?: string;
  score: number;
  type: 'adopt' | 'good' | 'skip';
}

export interface CoachingResult {
  overallScore: number;
  verdict: string;
  dtwDistance: number;
  alignmentRatio: number;
  phaseScores: PhaseScore[];
  jointAngles: JointAngle[];
  recommendations: Recommendation[];
  bodyPartScores: Record<string, { pro: number; student: number; grade: string }>;
  deliveryType?: string | null;
  releaseFrame?: number | null;
}

export interface Dataset {
  name: string;
  clips?: number;
  frames?: number;
  classes: number;
  status: 'active' | 'pending';
  path: string;
  description: string;
  tags: string[];
}

export interface ShotDistribution {
  name: string;
  count: number;
  pct: number;
}

export interface DeliveryStats {
  type: string;
  count: number;
  economy: number;
  wickets: number;
}

export interface StudentProgress {
  id: string;
  name: string;
  sessions: number;
  lastSeen: string;
  overallScore: number;
  skills: Record<string, number>;
  trend: number[];
}
