import { useLocation } from 'react-router-dom';
import { Search, Bell, User, Cpu } from 'lucide-react';
import { IS_DEMO } from '../../services/demo';

const TITLES: Record<string, string> = {
  '/dashboard':           'Command Center',
  '/shot-analysis':       'Shot Analysis',
  '/bowling-analysis':    'Bowling Analysis',
  '/match-predictor':     'Match Predictor',
  '/dataset-explorer':    'Dataset Explorer',
  '/algorithm-comparison':'Algorithm Comparison',
  '/coaching-studio':     'Coaching Studio',
  '/progression-tracker': 'Progression Tracker',
  '/settings':            'Settings',
};

export default function TopBar() {
  const { pathname } = useLocation();
  const title = TITLES[pathname] ?? 'CricVision';

  return (
    <header className="h-16 flex items-center justify-between px-6 border-b border-border bg-surface flex-shrink-0">
      {/* Title */}
      <h1 className="font-heading font-bold text-xl text-fg tracking-wide">{title}</h1>

      <div className="flex items-center gap-3">
        {/* Model status */}
        <div className="hidden sm:flex items-center gap-2 px-3 py-1.5 rounded-full bg-surface2 border border-border text-xs text-muted">
          <span className="w-1.5 h-1.5 rounded-full bg-pitch animate-pulse" />
          <Cpu size={11} />
          <span>CricNet · Active</span>
        </div>

        {IS_DEMO && (
          <span className="hidden sm:block badge border-gold/30 text-gold bg-gold/5 text-xs">
            DEMO DATA
          </span>
        )}

        {/* Search */}
        <button className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-surface2 border border-border text-xs text-muted hover:text-fg transition-colors">
          <Search size={13} />
          <span className="hidden md:block">Search…</span>
          <kbd className="hidden md:block text-[10px] opacity-50 border border-border rounded px-1">⌘K</kbd>
        </button>

        {/* Notification */}
        <button className="relative p-2 rounded-lg hover:bg-surface2 text-muted hover:text-fg transition-colors">
          <Bell size={16} />
          <span className="absolute top-1.5 right-1.5 w-1.5 h-1.5 rounded-full bg-ball" />
        </button>

        {/* Profile */}
        <button className="flex items-center gap-2 p-1.5 rounded-lg hover:bg-surface2 transition-colors">
          <div className="w-7 h-7 rounded-full bg-pitch/20 border border-pitch/30 flex items-center justify-center">
            <User size={13} className="text-pitch" />
          </div>
        </button>
      </div>
    </header>
  );
}
