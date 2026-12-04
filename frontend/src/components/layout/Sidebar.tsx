import { NavLink, useLocation } from 'react-router-dom';
import { motion, AnimatePresence } from 'framer-motion';
import {
  LayoutDashboard, Video, Zap, TrendingUp, Database,
  BarChart3, Users, Settings, ChevronLeft, ChevronRight
} from 'lucide-react';

const NAV = [
  { to: '/dashboard',          label: 'Dashboard',          icon: LayoutDashboard },
  { to: '/shot-analysis',      label: 'Shot Analysis',      icon: Video           },
  { to: '/bowling-analysis',   label: 'Bowling Analysis',   icon: Zap             },
  { to: '/coaching-studio',    label: 'Coaching Studio',    icon: Users           },
  { to: '/progression-tracker',label: 'Progression',        icon: TrendingUp      },
  { to: '/dataset-explorer',   label: 'Datasets',           icon: Database        },
  { to: '/algorithm-comparison',label: 'Algorithms',        icon: BarChart3       },
  { to: '/settings',           label: 'Settings',           icon: Settings        },
];

interface Props { collapsed: boolean; onToggle: () => void; }

export default function Sidebar({ collapsed, onToggle }: Props) {
  const { pathname } = useLocation();

  return (
    <motion.aside
      animate={{ width: collapsed ? 64 : 220 }}
      transition={{ duration: 0.22, ease: 'easeInOut' }}
      className="relative flex flex-col bg-surface border-r border-border h-screen overflow-hidden flex-shrink-0 z-20"
    >
      {/* Logo */}
      <div className="flex items-center gap-3 px-4 py-5 border-b border-border min-h-[64px]">
        <div className="w-8 h-8 rounded-lg bg-pitch flex items-center justify-center flex-shrink-0">
          <span className="text-bg font-bold text-sm font-heading">CV</span>
        </div>
        <AnimatePresence>
          {!collapsed && (
            <motion.span
              initial={{ opacity: 0, x: -10 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: -10 }}
              transition={{ duration: 0.15 }}
              className="font-heading font-bold text-lg text-fg tracking-wide whitespace-nowrap"
            >
              CricVision
            </motion.span>
          )}
        </AnimatePresence>
      </div>

      {/* Nav */}
      <nav className="flex-1 py-4 overflow-y-auto overflow-x-hidden">
        {NAV.map(({ to, label, icon: Icon }) => {
          const active = pathname === to || pathname.startsWith(to + '/');
          return (
            <NavLink
              key={to}
              to={to}
              title={collapsed ? label : undefined}
              className={`flex items-center gap-3 px-4 py-2.5 mx-2 rounded-lg text-sm transition-all duration-150 group relative
                ${active
                  ? 'bg-pitch/10 text-pitch border border-pitch/20'
                  : 'text-muted hover:text-fg hover:bg-surface2'
                }`}
            >
              {active && (
                <motion.div
                  layoutId="activeNav"
                  className="absolute inset-0 bg-pitch/10 rounded-lg border border-pitch/20"
                  transition={{ duration: 0.2 }}
                />
              )}
              <Icon size={16} className="relative flex-shrink-0" />
              <AnimatePresence>
                {!collapsed && (
                  <motion.span
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    exit={{ opacity: 0 }}
                    transition={{ duration: 0.15 }}
                    className="relative whitespace-nowrap font-medium"
                  >
                    {label}
                  </motion.span>
                )}
              </AnimatePresence>
            </NavLink>
          );
        })}
      </nav>

      {/* Collapse toggle */}
      <button
        onClick={onToggle}
        className="flex items-center justify-center h-10 border-t border-border text-muted hover:text-fg transition-colors"
        aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
      >
        {collapsed ? <ChevronRight size={14} /> : <ChevronLeft size={14} />}
      </button>
    </motion.aside>
  );
}
