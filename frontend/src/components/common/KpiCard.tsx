import { motion } from 'framer-motion';
import { TrendingUp, TrendingDown, Minus } from 'lucide-react';
import type { KPI } from '../../types';

interface Props extends KPI { delay?: number; }

export default function KpiCard({ label, value, delta, trend, unit, delay = 0 }: Props) {
  const TrendIcon = trend === 'up' ? TrendingUp : trend === 'down' ? TrendingDown : Minus;
  const trendColor = trend === 'up' ? 'text-pitch' : trend === 'down' ? 'text-ball' : 'text-muted';

  return (
    <motion.div
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35, delay }}
      className="card p-5 flex flex-col gap-2"
    >
      <p className="section-label">{label}</p>
      <div className="flex items-end gap-2">
        <span className="font-heading font-bold text-3xl text-fg">{value}</span>
        {unit && <span className="text-xs text-muted mb-1">{unit}</span>}
      </div>
      {delta && (
        <div className={`flex items-center gap-1 text-xs ${trendColor}`}>
          <TrendIcon size={11} />
          <span>{delta}</span>
        </div>
      )}
    </motion.div>
  );
}
